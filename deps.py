#!/usr/bin/env python3
"""Resolve and cache version-pinned Java dependencies (CloudSim Plus 6.4.3 + ECJ 3.38.0)."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

MAVEN_CENTRAL = "https://repo1.maven.org/maven2"
CLOUDSIM_PLUS_COORD = ("org.cloudsimplus", "cloudsim-plus", "6.4.3")
ECJ_COORD = ("org.eclipse.jdt", "ecj", "3.38.0")
USER_AGENT = "ForeCastVM/1.0"


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    child = _find_child(elem, name)
    if child is not None and child.text:
        return child.text.strip()
    return default


def _artifact_base_url(group: str, artifact: str, version: str) -> str:
    return f"{MAVEN_CENTRAL}/{group.replace('.', '/')}/{artifact}/{version}/{artifact}-{version}"


def _download_with_sha1(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()

    # Verify against Maven Central .sha1 when available
    try:
        sha1_req = urllib.request.Request(url + ".sha1", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(sha1_req, timeout=30) as sresp:
            expected_sha1 = sresp.read().decode("utf-8").strip().split()[0].lower()
        actual_sha1 = hashlib.sha1(data).hexdigest().lower()
        if actual_sha1 != expected_sha1:
            raise RuntimeError(f"SHA1 mismatch for {url}: expected {expected_sha1}, got {actual_sha1}")
    except urllib.error.HTTPError:
        pass

    dest.write_bytes(data)
    return dest


def _parse_pom(group: str, artifact: str, version: str, pom_cache: Path) -> dict:
    pom_path = pom_cache / f"{group}_{artifact}_{version}.pom"
    url = _artifact_base_url(group, artifact, version) + ".pom"
    _download_with_sha1(url, pom_path)
    root = ET.fromstring(pom_path.read_text(encoding="utf-8"))

    props: dict[str, str] = {}
    managed: dict[tuple[str, str], str] = {}

    parent_elem = _find_child(root, "parent")
    if parent_elem is not None:
        pg = _child_text(parent_elem, "groupId")
        pa = _child_text(parent_elem, "artifactId")
        pv = _child_text(parent_elem, "version")
        if pg and pa and pv:
            parent_info = _parse_pom(pg, pa, pv, pom_cache)
            props.update(parent_info["properties"])
            managed.update(parent_info["managed"])

    props["project.groupId"] = _child_text(root, "groupId") or props.get("project.groupId", group)
    props["project.artifactId"] = artifact
    props["project.version"] = _child_text(root, "version") or props.get("project.version", version)
    props["pom.version"] = props["project.version"]

    props_elem = _find_child(root, "properties")
    if props_elem is not None:
        for child in props_elem:
            if child.text:
                props[_strip_ns(child.tag)] = child.text.strip()

    def resolve_str(val: str) -> str:
        for _ in range(5):
            if "${" not in val:
                break
            val = re.sub(r"\$\{([^}]+)\}", lambda m: props.get(m.group(1), m.group(0)), val)
        return val

    dep_mgmt = _find_child(root, "dependencyManagement")
    if dep_mgmt is not None:
        deps_node = _find_child(dep_mgmt, "dependencies")
        if deps_node is not None:
            for dep in deps_node:
                if _strip_ns(dep.tag) != "dependency":
                    continue
                dg = resolve_str(_child_text(dep, "groupId"))
                da = resolve_str(_child_text(dep, "artifactId"))
                dv = resolve_str(_child_text(dep, "version"))
                if dg and da and dv and "${" not in dv:
                    managed[(dg, da)] = dv

    deps: list[tuple[str, str, str]] = []
    deps_node = _find_child(root, "dependencies")
    if deps_node is not None:
        for dep in deps_node:
            if _strip_ns(dep.tag) != "dependency":
                continue
            scope = resolve_str(_child_text(dep, "scope", "compile"))
            optional = resolve_str(_child_text(dep, "optional", "false")).lower() == "true"
            if scope in ("test", "provided", "system") or optional:
                continue
            dg = resolve_str(_child_text(dep, "groupId"))
            da = resolve_str(_child_text(dep, "artifactId"))
            dv = resolve_str(_child_text(dep, "version"))
            if not dv:
                dv = managed.get((dg, da), "")
            if not dv or "${" in dv:
                continue
            # Strip Maven version range brackets if any simple single pin exists
            dv_clean = dv.strip("[]()")
            if "," in dv_clean:
                dv_clean = dv_clean.split(",")[0].strip()
            if dg and da and dv_clean:
                deps.append((dg, da, dv_clean))

    return {"properties": props, "managed": managed, "dependencies": deps}


def resolve_java_dependencies(cache_dir: Path = Path(".cache/jars")) -> tuple[Path, list[Path]]:
    """Ensure ECJ 3.38.0 and CloudSim Plus 6.4.3 (+ transitive JARs) are cached locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pom_cache = cache_dir / "poms"
    manifest_path = cache_dir / "jars.manifest.json"

    # Fast path if manifest exists and all referenced JARs are present
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ecj_path = Path(manifest["ecj_jar"])
        cp_paths = [Path(p) for p in manifest["classpath_jars"]]
        if ecj_path.exists() and all(p.exists() for p in cp_paths):
            return ecj_path, cp_paths

    # Download ECJ 3.38.0
    eg, ea, ev = ECJ_COORD
    ecj_jar = cache_dir / f"{ea}-{ev}.jar"
    _download_with_sha1(_artifact_base_url(eg, ea, ev) + ".jar", ecj_jar)

    # Resolve CloudSim Plus 6.4.3 breadth-first, pinning first-seen version per (group, artifact)
    seen: dict[tuple[str, str], str] = {}
    queue: list[tuple[str, str, str]] = [CLOUDSIM_PLUS_COORD]
    while queue:
        g, a, v = queue.pop(0)
        if (g, a) in seen:
            continue
        seen[(g, a)] = v
        info = _parse_pom(g, a, v, pom_cache)
        for dg, da, dv in info["dependencies"]:
            if (dg, da) not in seen:
                queue.append((dg, da, dv))

    classpath_jars: list[Path] = []
    artifact_records: list[dict[str, str]] = []
    for (g, a), v in seen.items():
        jar_path = cache_dir / f"{a}-{v}.jar"
        _download_with_sha1(_artifact_base_url(g, a, v) + ".jar", jar_path)
        classpath_jars.append(jar_path)
        sha256 = hashlib.sha256(jar_path.read_bytes()).hexdigest()
        artifact_records.append(
            {"group": g, "artifact": a, "version": v, "path": str(jar_path).replace("\\", "/"), "sha256": sha256}
        )

    manifest = {
        "ecj_jar": str(ecj_jar).replace("\\", "/"),
        "classpath_jars": [str(p).replace("\\", "/") for p in classpath_jars],
        "artifacts": artifact_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ecj_jar, classpath_jars


if __name__ == "__main__":
    ecj, jars = resolve_java_dependencies()
    print(f"Resolved ECJ: {ecj}")
    print(f"Resolved {len(jars)} classpath JARs for CloudSim Plus 6.4.3")
