package forecastvm;

import ch.qos.logback.classic.Level;
import org.cloudbus.cloudsim.allocationpolicies.VmAllocationPolicySimple;
import org.cloudbus.cloudsim.brokers.DatacenterBrokerSimple;
import org.cloudbus.cloudsim.cloudlets.Cloudlet;
import org.cloudbus.cloudsim.cloudlets.CloudletSimple;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.datacenters.DatacenterSimple;
import org.cloudbus.cloudsim.hosts.Host;
import org.cloudbus.cloudsim.hosts.HostSimple;
import org.cloudbus.cloudsim.resources.Pe;
import org.cloudbus.cloudsim.resources.PeSimple;
import org.cloudbus.cloudsim.schedulers.cloudlet.CloudletSchedulerSpaceShared;
import org.cloudbus.cloudsim.schedulers.vm.VmSchedulerSpaceShared;
import org.cloudbus.cloudsim.utilizationmodels.UtilizationModelFull;
import org.cloudbus.cloudsim.vms.Vm;
import org.cloudbus.cloudsim.vms.VmSimple;
import org.cloudsimplus.util.Log;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.TreeMap;

/**
 * ForeCastVM CloudSim Plus 6.4.3 simulator.
 * Evaluates FIRST_FIT, MBFD, PREDICTIVE, PREDICTIVE_PERSISTENCE, and optional PREDICTIVE_DA
 * across independent 300-second trace intervals with strict no-leakage planning.
 */
public class Simulator {

    public static final String SIMULATOR_VERSION = "cloudsim-plus-6.4.3";
    public static final int HOST_COUNT = 8;
    public static final int HOST_SLOTS = 12;
    public static final long HOST_RAM_MB = 6144L;
    public static final long HOST_BW = 1200L;
    public static final long HOST_STORAGE_MB = 12000L;
    public static final double NOMINAL_PE_MIPS = 1000.0;

    public static final long VM_RAM_MB = 512L;
    public static final long VM_BW = 100L;
    public static final long VM_STORAGE_MB = 1000L;
    public static final double NOMINAL_VM_MIPS = 1000.0;
    public static final double FLOOR_VM_MIPS = 10.0;

    public static final double[] LOGICAL_BUDGETS = {1800.0, 2100.0, 2400.0, 2700.0, 1800.0, 2100.0, 2400.0, 2700.0};
    public static final double[] IDLE_WATTS = {108.0, 118.0, 124.0, 135.0, 108.0, 118.0, 124.0, 135.0};
    public static final double[] MAX_WATTS = {188.0, 208.0, 220.0, 240.0, 188.0, 208.0, 220.0, 240.0};
    public static final double SLEEP_WATTS = 12.0;

    public static final double MIGRATION_DELAY_SEC = 15.0;
    public static final double MIGRATION_ENERGY_KWH = 0.002;
    public static final double MBFD_OVERLOAD_PENALTY = 4.0;
    public static final double SLA_SOFT_THRESHOLD = 0.80;

    public enum PolicyId {
        FIRST_FIT,
        MBFD,
        PREDICTIVE,
        PREDICTIVE_PERSISTENCE,
        PREDICTIVE_DA
    }

    /** Strictly separated planner input: contains NO actualCpu field. */
    public record PlannerVmInput(int vmId, double observedCpu, double forecastCpu) {}

    /** Strictly separated realized workload input: read ONLY after placement is fixed. */
    public record RealizedVmDemand(int vmId, double actualCpu) {}

    public record PredictiveWeights(double energy, double migration, double slaRisk, double utilization) {}

    public record PlannedDecision(
            int vmId,
            int plannedHost,
            Integer previousHost,
            double score,
            boolean migrated,
            double observedCpu,
            double forecastCpu
    ) {}

    public record DecisionRow(
            PolicyId policy,
            int tick,
            int vmId,
            int plannedHost,
            int actualHost,
            Integer previousHost,
            double score,
            boolean migrated,
            double observedCpu,
            double forecastCpu,
            double actualCpu,
            long workMi,
            double effectiveVmMips,
            Double finishTimeSec,
            Boolean slaMet
    ) {}

    public record TimelineRow(
            PolicyId policy,
            int tick,
            double energyKwh,
            int activeHosts,
            int overloadedHosts,
            int positiveWorkJobs,
            int onTimeJobs,
            int slaMisses,
            int logicalMigrations,
            double activeCpuUtilizationPct,
            double meanResponseSec
    ) {}

    public record PolicyMetrics(
            PolicyId policy,
            double modeledEnergyKwh,
            double slaMissRatePct,
            int logicalMigrations,
            int overloadedHostTicks,
            double activeCpuUtilizationPct,
            double activeHostSharePct,
            double meanResponseSec,
            double onTimeThroughputPerHour,
            int submittedPositiveJobs,
            int onTimeJobs,
            int totalDecisionRows
    ) {}

    private static final class TickData {
        final List<PlannerVmInput> plannerInputs = new ArrayList<>();
        final Map<Integer, RealizedVmDemand> realizedByVm = new HashMap<>();
    }

    public static void main(String[] args) throws Exception {
        Log.setLevel(Level.OFF);

        Path forecastCsv = null;
        Path outDir = null;
        double stressMultiplier = 1.0;
        double stepSeconds = 300.0;
        double wEnergy = 0.45;
        double wMigration = 0.15;
        double wSla = 1.40;
        double wUtil = 0.10;
        double hysteresis = 0.0;
        boolean includeDa = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--forecast" -> forecastCsv = Paths.get(args[++i]);
                case "--out" -> outDir = Paths.get(args[++i]);
                case "--stress" -> stressMultiplier = Double.parseDouble(args[++i]);
                case "--step-seconds" -> stepSeconds = Double.parseDouble(args[++i]);
                case "--hysteresis" -> hysteresis = Double.parseDouble(args[++i]);
                case "--include-da" -> includeDa = true;
                case "--weights" -> {
                    wEnergy = Double.parseDouble(args[++i]);
                    wMigration = Double.parseDouble(args[++i]);
                    wSla = Double.parseDouble(args[++i]);
                    wUtil = Double.parseDouble(args[++i]);
                }
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }

        if (forecastCsv == null || outDir == null) {
            throw new IllegalArgumentException(
                    "Usage: Simulator --forecast <csv> --out <dir> [--stress <m>] [--weights wE wM wS wU] [--step-seconds <s>] [--hysteresis <u_max>] [--include-da]"
            );
        }
        validateConfig(stressMultiplier, stepSeconds, wEnergy, wMigration, wSla, wUtil, hysteresis);

        PredictiveWeights weights = new PredictiveWeights(wEnergy, wMigration, wSla, wUtil);
        TreeMap<Integer, TickData> ticks = loadBridgeCsv(forecastCsv);
        if (ticks.isEmpty()) {
            throw new IllegalStateException("Bridge CSV contains no ticks: " + forecastCsv);
        }

        List<PolicyId> activePolicies = new ArrayList<>();
        activePolicies.add(PolicyId.FIRST_FIT);
        activePolicies.add(PolicyId.MBFD);
        activePolicies.add(PolicyId.PREDICTIVE);
        activePolicies.add(PolicyId.PREDICTIVE_PERSISTENCE);
        if (includeDa) {
            activePolicies.add(PolicyId.PREDICTIVE_DA);
        }

        Files.createDirectories(outDir);
        List<PolicyMetrics> allMetrics = new ArrayList<>();
        List<TimelineRow> allTimeline = new ArrayList<>();
        List<DecisionRow> allDecisions = new ArrayList<>();

        for (PolicyId policy : activePolicies) {
            PolicyRunResult res = runPolicy(policy, ticks, stressMultiplier, stepSeconds, weights, hysteresis);
            allMetrics.add(res.metrics);
            allTimeline.addAll(res.timeline);
            allDecisions.addAll(res.decisions);
        }

        writeMetricsCsv(outDir.resolve("metrics.csv"), allMetrics);
        writeTimelineCsv(outDir.resolve("timeline.csv"), allTimeline);
        writeDecisionsCsv(outDir.resolve("decisions.csv"), allDecisions);
        writeSimulationJson(
                outDir.resolve("simulation.json"),
                forecastCsv,
                stressMultiplier,
                stepSeconds,
                weights,
                hysteresis,
                ticks.size(),
                allMetrics
        );

        System.out.printf(
                Locale.US,
                "Simulated %d ticks x %d policies (stress=%.2fx) -> %s%n",
                ticks.size(),
                activePolicies.size(),
                stressMultiplier,
                outDir
        );
    }

    private static void validateConfig(
            double stress, double stepSeconds, double wE, double wM, double wS, double wU, double hysteresis
    ) {
        if (!Double.isFinite(stress) || stress <= 0.0) {
            throw new IllegalArgumentException("Stress multiplier must be finite and > 0, got: " + stress);
        }
        if (!Double.isFinite(stepSeconds) || stepSeconds <= 0.0) {
            throw new IllegalArgumentException("Step seconds must be finite and > 0, got: " + stepSeconds);
        }
        if (!Double.isFinite(hysteresis) || hysteresis < 0.0) {
            throw new IllegalArgumentException("Hysteresis threshold must be finite and >= 0, got: " + hysteresis);
        }
        double[] ws = {wE, wM, wS, wU};
        for (double w : ws) {
            if (!Double.isFinite(w) || w < 0.0) {
                throw new IllegalArgumentException("All predictive weights must be finite and >= 0.");
            }
        }
    }

    private static TreeMap<Integer, TickData> loadBridgeCsv(Path csvPath) throws IOException {
        TreeMap<Integer, TickData> ticks = new TreeMap<>();
        try (BufferedReader reader = Files.newBufferedReader(csvPath, StandardCharsets.UTF_8)) {
            String header = reader.readLine();
            if (!"tick,vm_id,observed_cpu,forecast_cpu,actual_cpu".equals(header)) {
                throw new IllegalArgumentException("Unexpected Bridge CSV header: " + header);
            }
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                String[] parts = line.split(",");
                if (parts.length != 5) {
                    throw new IllegalArgumentException("Malformed Bridge CSV row: " + line);
                }
                int tick = Integer.parseInt(parts[0].trim());
                int vmId = Integer.parseInt(parts[1].trim());
                double observed = Double.parseDouble(parts[2].trim());
                double forecast = Double.parseDouble(parts[3].trim());
                double actual = Double.parseDouble(parts[4].trim());

                validateUnitInterval(observed, "observed_cpu", tick, vmId);
                validateUnitInterval(forecast, "forecast_cpu", tick, vmId);
                validateUnitInterval(actual, "actual_cpu", tick, vmId);

                TickData td = ticks.computeIfAbsent(tick, k -> new TickData());
                if (td.realizedByVm.containsKey(vmId)) {
                    throw new IllegalArgumentException("Duplicate (tick, vm_id): (" + tick + ", " + vmId + ")");
                }
                td.plannerInputs.add(new PlannerVmInput(vmId, observed, forecast));
                td.realizedByVm.put(vmId, new RealizedVmDemand(vmId, actual));
            }
        }
        for (TickData td : ticks.values()) {
            td.plannerInputs.sort(Comparator.comparingInt(PlannerVmInput::vmId));
        }
        return ticks;
    }

    private static void validateUnitInterval(double v, String field, int tick, int vmId) {
        if (!Double.isFinite(v) || v < 0.0 || v > 1.0) {
            throw new IllegalArgumentException(
                    String.format(Locale.US, "%s out of [0,1] at tick=%d vm=%d: %f", field, tick, vmId, v)
            );
        }
    }

    private record PolicyRunResult(
            PolicyMetrics metrics,
            List<TimelineRow> timeline,
            List<DecisionRow> decisions
    ) {}

    private static PolicyRunResult runPolicy(
            PolicyId policy,
            TreeMap<Integer, TickData> ticks,
            double stress,
            double stepSeconds,
            PredictiveWeights weights,
            double hysteresis
    ) {
        Map<Integer, Integer> priorHostByVm = new HashMap<>();
        List<TimelineRow> timeline = new ArrayList<>();
        List<DecisionRow> decisions = new ArrayList<>();

        double totalEnergyKwh = 0.0;
        int totalMigrations = 0;
        int totalOverloadedHostTicks = 0;
        int totalActiveHostSlots = 0;
        double sumActiveHostUtil = 0.0;
        int totalPositiveJobs = 0;
        int totalOnTimeJobs = 0;
        double sumResponseSec = 0.0;

        for (Map.Entry<Integer, TickData> entry : ticks.entrySet()) {
            int tick = entry.getKey();
            TickData td = entry.getValue();

            // 1. Plan purely from PlannerVmInput (observedCpu, forecastCpu) and priorHostByVm
            List<PlannedDecision> planned = (policy == PolicyId.PREDICTIVE_DA)
                    ? planPredictiveDA(
                            Collections.unmodifiableList(td.plannerInputs),
                            Collections.unmodifiableMap(priorHostByVm),
                            stress,
                            weights,
                            hysteresis,
                            tick
                    )
                    : planTick(
                            policy,
                            Collections.unmodifiableList(td.plannerInputs),
                            Collections.unmodifiableMap(priorHostByVm),
                            stress,
                            weights,
                            hysteresis,
                            tick
                    );

            // 2. Realize workload using RealizedVmDemand only AFTER planning completes
            double[] realizedHostLoad = new double[HOST_COUNT];
            int[] hostVmCount = new int[HOST_COUNT];
            Map<Integer, Double> actualMipsByVm = new HashMap<>();
            Map<Integer, Integer> plannedHostByVm = new HashMap<>();
            Map<Integer, PlannedDecision> decisionByVm = new HashMap<>();

            for (PlannedDecision d : planned) {
                RealizedVmDemand realized = td.realizedByVm.get(d.vmId());
                double demandMips = NOMINAL_VM_MIPS * Math.min(1.0, realized.actualCpu() * stress);
                actualMipsByVm.put(d.vmId(), demandMips);
                plannedHostByVm.put(d.vmId(), d.plannedHost());
                decisionByVm.put(d.vmId(), d);
                realizedHostLoad[d.plannedHost()] += demandMips;
                hostVmCount[d.plannedHost()]++;
            }

            // Compute contention factor and effective VM MIPS per host
            double[] contentionByHost = new double[HOST_COUNT];
            double[] effectiveMipsByHost = new double[HOST_COUNT];
            for (int h = 0; h < HOST_COUNT; h++) {
                double contention = (realizedHostLoad[h] <= 0.0)
                        ? 1.0
                        : Math.min(1.0, LOGICAL_BUDGETS[h] / realizedHostLoad[h]);
                contentionByHost[h] = contention;
                effectiveMipsByHost[h] = Math.max(
                        FLOOR_VM_MIPS,
                        Math.min(NOMINAL_VM_MIPS, NOMINAL_VM_MIPS * contention)
                );
            }

            // 3. Execute inside a fresh CloudSim Plus 6.4.3 simulation for this slot
            CloudSim simulation = new CloudSim();
            List<Host> hosts = new ArrayList<>(HOST_COUNT);
            for (int h = 0; h < HOST_COUNT; h++) {
                List<Pe> pes = new ArrayList<>(HOST_SLOTS);
                for (int p = 0; p < HOST_SLOTS; p++) {
                    pes.add(new PeSimple(NOMINAL_PE_MIPS));
                }
                HostSimple host = new HostSimple(HOST_RAM_MB, HOST_BW, HOST_STORAGE_MB, pes);
                host.setId(h);
                host.setVmScheduler(new VmSchedulerSpaceShared());
                hosts.add(host);
            }

            VmAllocationPolicySimple allocationPolicy = new VmAllocationPolicySimple(
                    (allocPolicy, vm) -> {
                        Integer targetHostId = plannedHostByVm.get((int) vm.getId());
                        if (targetHostId == null || targetHostId < 0 || targetHostId >= hosts.size()) {
                            return Optional.empty();
                        }
                        return Optional.of(hosts.get(targetHostId));
                    }
            );

            new DatacenterSimple(simulation, hosts, allocationPolicy);
            DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);

            List<Vm> vms = new ArrayList<>(planned.size());
            Map<Integer, Vm> vmById = new HashMap<>();
            Map<Integer, Cloudlet> cloudletByVmId = new HashMap<>();
            List<Cloudlet> cloudlets = new ArrayList<>();
            Map<Integer, Long> workMiByVm = new HashMap<>();

            // Submit in deterministic ascending vmId order
            List<PlannedDecision> orderedByVm = new ArrayList<>(planned);
            orderedByVm.sort(Comparator.comparingInt(PlannedDecision::vmId));

            for (PlannedDecision d : orderedByVm) {
                int vmId = d.vmId();
                double effMips = effectiveMipsByHost[d.plannedHost()];
                VmSimple vm = new VmSimple(vmId, effMips, 1);
                vm.setRam(VM_RAM_MB)
                        .setBw(VM_BW)
                        .setSize(VM_STORAGE_MB)
                        .setCloudletScheduler(new CloudletSchedulerSpaceShared());
                vms.add(vm);
                vmById.put(vmId, vm);

                long workMi = Math.round(actualMipsByVm.get(vmId) * stepSeconds);
                workMiByVm.put(vmId, workMi);
                if (workMi > 0L) {
                    CloudletSimple cl = new CloudletSimple(vmId, workMi, 1L);
                    cl.setUtilizationModelCpu(new UtilizationModelFull());
                    cl.setVm(vm);
                    cloudlets.add(cl);
                    cloudletByVmId.put(vmId, cl);
                }
            }

            broker.submitVmList(vms);
            if (!cloudlets.isEmpty()) {
                broker.submitCloudletList(cloudlets);
            }

            simulation.start();

            // 4. Verify actual broker placements and collect metrics
            int tickMigrations = 0;
            int tickPositiveJobs = 0;
            int tickOnTimeJobs = 0;
            double tickResponseSum = 0.0;

            for (PlannedDecision d : orderedByVm) {
                int vmId = d.vmId();
                Vm vm = vmById.get(vmId);
                Host actualHostObj = vm.getHost();
                if (actualHostObj == null || actualHostObj == Host.NULL) {
                    throw new IllegalStateException(
                            String.format(Locale.US, "Policy %s tick %d VM %d failed host placement", policy, tick, vmId)
                    );
                }
                int actualHost = (int) actualHostObj.getId();
                if (actualHost != d.plannedHost()) {
                    throw new IllegalStateException(
                            String.format(
                                    Locale.US,
                                    "Placement mismatch at policy=%s tick=%d vm=%d: planned=%d actual=%d",
                                    policy, tick, vmId, d.plannedHost(), actualHost
                            )
                    );
                }

                if (d.migrated()) {
                    tickMigrations++;
                }

                long workMi = workMiByVm.get(vmId);
                double effMips = effectiveMipsByHost[actualHost];
                double actualCpu = td.realizedByVm.get(vmId).actualCpu();

                Double finishTimeSec = null;
                Boolean slaMet = null;
                if (workMi > 0L) {
                    Cloudlet cl = cloudletByVmId.get(vmId);
                    if (cl.getStatus() != Cloudlet.Status.SUCCESS) {
                        throw new IllegalStateException(
                                String.format(Locale.US, "Cloudlet did not succeed: policy=%s tick=%d vm=%d status=%s",
                                        policy, tick, vmId, cl.getStatus())
                        );
                    }
                    double elapsed = cl.getFinishTime() + (d.migrated() ? MIGRATION_DELAY_SEC : 0.0);
                    boolean onTime = elapsed <= stepSeconds + 1e-9;
                    finishTimeSec = elapsed;
                    slaMet = onTime;

                    tickPositiveJobs++;
                    tickResponseSum += elapsed;
                    if (onTime) {
                        tickOnTimeJobs++;
                    }
                }

                decisions.add(new DecisionRow(
                        policy,
                        tick,
                        vmId,
                        d.plannedHost(),
                        actualHost,
                        d.previousHost(),
                        d.score(),
                        d.migrated(),
                        d.observedCpu(),
                        d.forecastCpu(),
                        actualCpu,
                        workMi,
                        effMips,
                        finishTimeSec,
                        slaMet
                ));
                priorHostByVm.put(vmId, actualHost);
            }

            // Host power & utilization accounting for this interval
            double sumWatts = 0.0;
            int tickActiveHosts = 0;
            int tickOverloaded = 0;
            double tickActiveUtilSum = 0.0;

            for (int h = 0; h < HOST_COUNT; h++) {
                double rawUtil = realizedHostLoad[h] / LOGICAL_BUDGETS[h];
                double cappedUtil = Math.min(1.0, rawUtil);
                if (hostVmCount[h] > 0) {
                    tickActiveHosts++;
                    tickActiveUtilSum += cappedUtil;
                    sumWatts += IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * cappedUtil;
                } else {
                    sumWatts += SLEEP_WATTS;
                }
                if (realizedHostLoad[h] > LOGICAL_BUDGETS[h] + 1e-9) {
                    tickOverloaded++;
                }
            }

            double tickEnergyKwh = (sumWatts * stepSeconds) / 3_600_000.0 + tickMigrations * MIGRATION_ENERGY_KWH;
            double tickActiveUtilPct = (tickActiveHosts > 0) ? (100.0 * tickActiveUtilSum / tickActiveHosts) : 0.0;
            double tickMeanResponse = (tickPositiveJobs > 0) ? (tickResponseSum / tickPositiveJobs) : 0.0;

            timeline.add(new TimelineRow(
                    policy,
                    tick,
                    tickEnergyKwh,
                    tickActiveHosts,
                    tickOverloaded,
                    tickPositiveJobs,
                    tickOnTimeJobs,
                    tickPositiveJobs - tickOnTimeJobs,
                    tickMigrations,
                    tickActiveUtilPct,
                    tickMeanResponse
            ));

            totalEnergyKwh += tickEnergyKwh;
            totalMigrations += tickMigrations;
            totalOverloadedHostTicks += tickOverloaded;
            totalActiveHostSlots += tickActiveHosts;
            sumActiveHostUtil += tickActiveUtilSum;
            totalPositiveJobs += tickPositiveJobs;
            totalOnTimeJobs += tickOnTimeJobs;
            sumResponseSec += tickResponseSum;
        }

        int totalTicks = ticks.size();
        double slaMissRatePct = (totalPositiveJobs > 0)
                ? 100.0 * (totalPositiveJobs - totalOnTimeJobs) / totalPositiveJobs
                : 0.0;
        double activeCpuUtilPct = (totalActiveHostSlots > 0)
                ? 100.0 * sumActiveHostUtil / totalActiveHostSlots
                : 0.0;
        double activeHostSharePct = 100.0 * totalActiveHostSlots / (HOST_COUNT * (double) totalTicks);
        double meanResponseSec = (totalPositiveJobs > 0) ? (sumResponseSec / totalPositiveJobs) : 0.0;
        double totalReplayHours = (totalTicks * stepSeconds) / 3600.0;
        double throughputPerHour = (totalReplayHours > 0.0) ? (totalOnTimeJobs / totalReplayHours) : 0.0;

        PolicyMetrics metrics = new PolicyMetrics(
                policy,
                totalEnergyKwh,
                slaMissRatePct,
                totalMigrations,
                totalOverloadedHostTicks,
                activeCpuUtilPct,
                activeHostSharePct,
                meanResponseSec,
                throughputPerHour,
                totalPositiveJobs,
                totalOnTimeJobs,
                decisions.size()
        );
        return new PolicyRunResult(metrics, timeline, decisions);
    }

    private static List<PlannedDecision> planTick(
            PolicyId policy,
            List<PlannerVmInput> inputs,
            Map<Integer, Integer> priorHostByVm,
            double stress,
            PredictiveWeights weights,
            double hysteresis,
            int tick
    ) {
        int[] hostSlotsUsed = new int[HOST_COUNT];
        long[] hostRamUsed = new long[HOST_COUNT];
        long[] hostBwUsed = new long[HOST_COUNT];
        long[] hostStorageUsed = new long[HOST_COUNT];
        double[] hostPlannedMips = new double[HOST_COUNT];

        List<PlannerVmInput> ordered = new ArrayList<>(inputs);
        switch (policy) {
            case FIRST_FIT -> ordered.sort(Comparator.comparingInt(PlannerVmInput::vmId));
            case MBFD, PREDICTIVE_PERSISTENCE -> ordered.sort(
                    Comparator.comparingDouble(PlannerVmInput::observedCpu).reversed()
                            .thenComparingInt(PlannerVmInput::vmId)
            );
            case PREDICTIVE, PREDICTIVE_DA -> ordered.sort(
                    Comparator.comparingDouble(PlannerVmInput::forecastCpu).reversed()
                            .thenComparingInt(PlannerVmInput::vmId)
            );
        }

        List<PlannedDecision> decisions = new ArrayList<>(ordered.size());
        for (PlannerVmInput vm : ordered) {
            Integer prevHost = priorHostByVm.get(vm.vmId());
            int chosenHost = -1;
            double bestScore = Double.POSITIVE_INFINITY;

            if (policy == PolicyId.FIRST_FIT) {
                for (int h = 0; h < HOST_COUNT; h++) {
                    if (isHostFeasible(h, hostSlotsUsed, hostRamUsed, hostBwUsed, hostStorageUsed)) {
                        chosenHost = h;
                        bestScore = 0.0;
                        break;
                    }
                }
            } else if (policy == PolicyId.MBFD) {
                double candMips = NOMINAL_VM_MIPS * Math.min(1.0, vm.observedCpu() * stress);
                for (int h = 0; h < HOST_COUNT; h++) {
                    if (!isHostFeasible(h, hostSlotsUsed, hostRamUsed, hostBwUsed, hostStorageUsed)) {
                        continue;
                    }
                    double score = scoreMbfd(h, hostSlotsUsed[h], hostPlannedMips[h], candMips);
                    if (score < bestScore) {
                        bestScore = score;
                        chosenHost = h;
                    }
                }
            } else {
                // Unified scoring path for PREDICTIVE and PREDICTIVE_PERSISTENCE
                double estimateCpu = (policy == PolicyId.PREDICTIVE) ? vm.forecastCpu() : vm.observedCpu();
                double candMips = NOMINAL_VM_MIPS * Math.min(1.0, estimateCpu * stress);
                if (hysteresis > 0.0
                        && prevHost != null
                        && isHostFeasible(prevHost, hostSlotsUsed, hostRamUsed, hostBwUsed, hostStorageUsed)
                        && (hostPlannedMips[prevHost] + candMips) / LOGICAL_BUDGETS[prevHost] <= hysteresis) {
                    chosenHost = prevHost;
                    bestScore = scorePredictive(
                            prevHost, hostSlotsUsed[prevHost], hostPlannedMips[prevHost], candMips, prevHost, weights
                    );
                } else {
                    for (int h = 0; h < HOST_COUNT; h++) {
                        if (!isHostFeasible(h, hostSlotsUsed, hostRamUsed, hostBwUsed, hostStorageUsed)) {
                            continue;
                        }
                        double score = scorePredictive(
                                h, hostSlotsUsed[h], hostPlannedMips[h], candMips, prevHost, weights
                        );
                        if (score < bestScore) {
                            bestScore = score;
                            chosenHost = h;
                        }
                    }
                }
            }

            if (chosenHost < 0) {
                throw new IllegalStateException(
                        String.format(Locale.US, "Infeasible placement for VM %d at tick %d under policy %s",
                                vm.vmId(), tick, policy)
                );
            }

            double plannedDemand = switch (policy) {
                case FIRST_FIT, MBFD, PREDICTIVE_PERSISTENCE ->
                        NOMINAL_VM_MIPS * Math.min(1.0, vm.observedCpu() * stress);
                case PREDICTIVE, PREDICTIVE_DA ->
                        NOMINAL_VM_MIPS * Math.min(1.0, vm.forecastCpu() * stress);
            };

            hostSlotsUsed[chosenHost]++;
            hostRamUsed[chosenHost] += VM_RAM_MB;
            hostBwUsed[chosenHost] += VM_BW;
            hostStorageUsed[chosenHost] += VM_STORAGE_MB;
            hostPlannedMips[chosenHost] += plannedDemand;

            boolean migrated = (prevHost != null && prevHost != chosenHost);
            decisions.add(new PlannedDecision(
                    vm.vmId(),
                    chosenHost,
                    prevHost,
                    bestScore,
                    migrated,
                    vm.observedCpu(),
                    vm.forecastCpu()
            ));
        }

        decisions.sort(Comparator.comparingInt(PlannedDecision::vmId));
        return decisions;
    }

    /**
     * Hybrid LSTM + MBFD + MM hotspot detection + Discrete Dragonfly Algorithm (DA-MBFD).
     * Operates strictly on PlannerVmInput (forecastCpu) and priorHostByVm.
     */
    private static List<PlannedDecision> planPredictiveDA(
            List<PlannerVmInput> inputs,
            Map<Integer, Integer> priorHostByVm,
            double stress,
            PredictiveWeights weights,
            double hysteresis,
            int tick
    ) {
        double effHysteresis = (hysteresis > 0.0) ? hysteresis : SLA_SOFT_THRESHOLD;
        List<PlannedDecision> seedPlan = planTick(
                PolicyId.PREDICTIVE, inputs, priorHostByVm, stress, weights, effHysteresis, tick
        );

        int nVms = inputs.size();
        Map<Integer, PlannerVmInput> inputByVm = new HashMap<>(nVms);
        for (PlannerVmInput in : inputs) {
            inputByVm.put(in.vmId(), in);
        }

        int[] baseHosts = new int[nVms];
        double[] demands = new double[nVms];
        Integer[] priors = new Integer[nVms];
        int[] hostSlots = new int[HOST_COUNT];
        double[] hostMips = new double[HOST_COUNT];

        for (int i = 0; i < nVms; i++) {
            PlannedDecision d = seedPlan.get(i);
            int h = d.plannedHost();
            baseHosts[i] = h;
            demands[i] = NOMINAL_VM_MIPS * Math.min(1.0, inputByVm.get(d.vmId()).forecastCpu() * stress);
            priors[i] = d.previousHost();
            hostSlots[h]++;
            hostMips[h] += demands[i];
        }

        // MM-style hotspot detection: VMs on overloaded (>0.80) or lightly loaded (<0.25) hosts
        List<Integer> hotspotIdx = new ArrayList<>();
        for (int i = 0; i < nVms; i++) {
            double u = hostMips[baseHosts[i]] / LOGICAL_BUDGETS[baseHosts[i]];
            if (u > SLA_SOFT_THRESHOLD || u < 0.25) {
                hotspotIdx.add(i);
            }
        }

        if (hotspotIdx.isEmpty()) {
            return seedPlan;
        }

        int m = hotspotIdx.size();
        int popSize = 12;
        int maxIters = 20;
        Random rng = new Random(2026L + tick);

        double[][] pos = new double[popSize][m];
        double[][] vel = new double[popSize][m];
        int[][] decoded = new int[popSize][m];
        double[] fit = new double[popSize];

        // Candidate 0 = seedPlan; remaining candidates = stochastic perturbations
        for (int p = 0; p < popSize; p++) {
            int[] full = baseHosts.clone();
            for (int k = 0; k < m; k++) {
                int idx = hotspotIdx.get(k);
                int hChoice = (p == 0) ? baseHosts[idx] : rng.nextInt(HOST_COUNT);
                pos[p][k] = hChoice;
                vel[p][k] = (rng.nextDouble() - 0.5) * 2.0;
                full[idx] = hChoice;
            }
            repairAndDecode(full, hotspotIdx, demands, decoded[p]);
            fit[p] = evaluateGlobalObjective(full, demands, priors, weights);
        }

        int[] foodFull = baseHosts.clone();
        double foodFit = evaluateGlobalObjective(foodFull, demands, priors, weights);
        double[] foodPos = new double[m];
        for (int k = 0; k < m; k++) {
            foodPos[k] = foodFull[hotspotIdx.get(k)];
        }
        double[] enemyPos = foodPos.clone();
        double enemyFit = foodFit;

        for (int p = 0; p < popSize; p++) {
            if (fit[p] < foodFit) {
                foodFit = fit[p];
                for (int k = 0; k < m; k++) {
                    foodPos[k] = decoded[p][k];
                    foodFull[hotspotIdx.get(k)] = decoded[p][k];
                }
            }
            if (fit[p] > enemyFit) {
                enemyFit = fit[p];
                for (int k = 0; k < m; k++) {
                    enemyPos[k] = decoded[p][k];
                }
            }
        }

        for (int iter = 0; iter < maxIters; iter++) {
            double progress = (double) iter / maxIters;
            double w = 0.9 - 0.5 * progress;
            double sW = 0.1 * (1.0 - progress);
            double aW = 0.1 * (1.0 - progress);
            double cW = 0.1 + 0.6 * progress;
            double fW = 2.0 * rng.nextDouble();
            double eW = 0.1 * (1.0 - progress);

            for (int p = 0; p < popSize; p++) {
                double[] sep = new double[m];
                double[] ali = new double[m];
                double[] coh = new double[m];
                int neighbors = 0;

                for (int q = 0; q < popSize; q++) {
                    if (q == p) {
                        continue;
                    }
                    neighbors++;
                    for (int k = 0; k < m; k++) {
                        sep[k] += pos[p][k] - pos[q][k];
                        ali[k] += vel[q][k];
                        coh[k] += pos[q][k];
                    }
                }

                if (neighbors > 0) {
                    for (int k = 0; k < m; k++) {
                        sep[k] = -sep[k];
                        ali[k] /= neighbors;
                        coh[k] = (coh[k] / neighbors) - pos[p][k];
                        double foodTerm = foodPos[k] - pos[p][k];
                        double enemyTerm = enemyPos[k] + pos[p][k];
                        vel[p][k] = sW * sep[k] + aW * ali[k] + cW * coh[k]
                                + fW * foodTerm + eW * enemyTerm + w * vel[p][k];
                        vel[p][k] = Math.max(-3.0, Math.min(3.0, vel[p][k]));
                        pos[p][k] = Math.max(0.0, Math.min(HOST_COUNT - 1.0, pos[p][k] + vel[p][k]));
                    }
                } else {
                    for (int k = 0; k < m; k++) {
                        pos[p][k] = Math.max(0.0, Math.min(HOST_COUNT - 1.0,
                                pos[p][k] + rng.nextGaussian() * 0.5));
                    }
                }

                int[] full = foodFull.clone();
                for (int k = 0; k < m; k++) {
                    full[hotspotIdx.get(k)] = (int) Math.round(pos[p][k]);
                }
                repairAndDecode(full, hotspotIdx, demands, decoded[p]);
                fit[p] = evaluateGlobalObjective(full, demands, priors, weights);
                for (int k = 0; k < m; k++) {
                    pos[p][k] = decoded[p][k];
                }

                if (fit[p] < foodFit) {
                    foodFit = fit[p];
                    foodFull = full.clone();
                    for (int k = 0; k < m; k++) {
                        foodPos[k] = decoded[p][k];
                    }
                }
                if (fit[p] > enemyFit) {
                    enemyFit = fit[p];
                    for (int k = 0; k < m; k++) {
                        enemyPos[k] = decoded[p][k];
                    }
                }
            }
        }

        // Convert final foodFull assignment into PlannedDecision records with per-VM scores
        int[] finalSlots = new int[HOST_COUNT];
        double[] finalMips = new double[HOST_COUNT];
        List<PlannedDecision> result = new ArrayList<>(nVms);
        for (int i = 0; i < nVms; i++) {
            PlannedDecision base = seedPlan.get(i);
            int h = foodFull[i];
            double score = scorePredictive(h, finalSlots[h], finalMips[h], demands[i], priors[i], weights);
            finalSlots[h]++;
            finalMips[h] += demands[i];
            boolean migrated = (priors[i] != null && priors[i] != h);
            result.add(new PlannedDecision(
                    base.vmId(),
                    h,
                    priors[i],
                    score,
                    migrated,
                    base.observedCpu(),
                    base.forecastCpu()
            ));
        }
        return result;
    }

    private static void repairAndDecode(
            int[] fullHosts,
            List<Integer> hotspotIdx,
            double[] demands,
            int[] outHotspotHosts
    ) {
        int[] slots = new int[HOST_COUNT];
        for (int i = 0; i < fullHosts.length; i++) {
            int h = Math.max(0, Math.min(HOST_COUNT - 1, fullHosts[i]));
            if (!hotspotIdx.contains(i)) {
                slots[h]++;
            }
            fullHosts[i] = h;
        }
        for (int k = 0; k < hotspotIdx.size(); k++) {
            int idx = hotspotIdx.get(k);
            int desired = fullHosts[idx];
            if (slots[desired] < HOST_SLOTS) {
                slots[desired]++;
                outHotspotHosts[k] = desired;
            } else {
                int bestH = -1;
                double bestDist = Double.POSITIVE_INFINITY;
                for (int h = 0; h < HOST_COUNT; h++) {
                    if (slots[h] < HOST_SLOTS) {
                        double d = Math.abs(h - desired) + 1e-4 * h;
                        if (d < bestDist) {
                            bestDist = d;
                            bestH = h;
                        }
                    }
                }
                if (bestH < 0) {
                    throw new IllegalStateException("Infeasible DA host repair");
                }
                slots[bestH]++;
                fullHosts[idx] = bestH;
                outHotspotHosts[k] = bestH;
            }
        }
    }

    private static double evaluateGlobalObjective(
            int[] hosts,
            double[] demands,
            Integer[] priors,
            PredictiveWeights weights
    ) {
        int[] counts = new int[HOST_COUNT];
        double[] mips = new double[HOST_COUNT];
        int migrations = 0;
        for (int i = 0; i < hosts.length; i++) {
            int h = hosts[i];
            counts[h]++;
            mips[h] += demands[i];
            if (priors[i] != null && priors[i] != h) {
                migrations++;
            }
        }
        double totalWatts = 0.0;
        double slaRisk = 0.0;
        double utilSum = 0.0;
        for (int h = 0; h < HOST_COUNT; h++) {
            totalWatts += computeHostWatts(h, counts[h], mips[h]);
            if (counts[h] > 0) {
                double u = mips[h] / LOGICAL_BUDGETS[h];
                slaRisk += Math.pow(Math.max(0.0, u - SLA_SOFT_THRESHOLD), 2.0);
                utilSum += Math.min(SLA_SOFT_THRESHOLD, u);
            }
        }
        return weights.energy() * (totalWatts / 200.0)
                + weights.migration() * migrations
                + weights.slaRisk() * slaRisk
                - weights.utilization() * utilSum;
    }

    private static boolean isHostFeasible(
            int h, int[] slotsUsed, long[] ramUsed, long[] bwUsed, long[] storageUsed
    ) {
        return slotsUsed[h] + 1 <= HOST_SLOTS
                && ramUsed[h] + VM_RAM_MB <= HOST_RAM_MB
                && bwUsed[h] + VM_BW <= HOST_BW
                && storageUsed[h] + VM_STORAGE_MB <= HOST_STORAGE_MB;
    }

    private static double computeHostWatts(int h, int vmCount, double plannedMips) {
        if (vmCount == 0) {
            return SLEEP_WATTS;
        }
        double util = Math.min(1.0, plannedMips / LOGICAL_BUDGETS[h]);
        return IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * util;
    }

    private static double scoreMbfd(int h, int vmCount, double plannedMips, double candMips) {
        double wattsBefore = computeHostWatts(h, vmCount, plannedMips);
        double projUtil = (plannedMips + candMips) / LOGICAL_BUDGETS[h];
        double wattsAfter = IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * Math.min(1.0, projUtil);
        double energyTerm = (wattsAfter - wattsBefore) / 200.0;
        double overloadPenalty = MBFD_OVERLOAD_PENALTY * Math.max(0.0, projUtil - 1.0);
        return energyTerm + overloadPenalty;
    }

    private static double scorePredictive(
            int h,
            int vmCount,
            double plannedMips,
            double candMips,
            Integer priorHost,
            PredictiveWeights weights
    ) {
        double wattsBefore = computeHostWatts(h, vmCount, plannedMips);
        double projUtil = (plannedMips + candMips) / LOGICAL_BUDGETS[h];
        double wattsAfter = IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * Math.min(1.0, projUtil);

        double energyTerm = (wattsAfter - wattsBefore) / 200.0;
        double migrationTerm = (priorHost != null && priorHost != h) ? 1.0 : 0.0;
        double slaRiskTerm = Math.pow(Math.max(0.0, projUtil - SLA_SOFT_THRESHOLD), 2.0);
        double utilizationTerm = Math.min(SLA_SOFT_THRESHOLD, projUtil);

        return weights.energy() * energyTerm
                + weights.migration() * migrationTerm
                + weights.slaRisk() * slaRiskTerm
                - weights.utilization() * utilizationTerm;
    }

    private static void writeMetricsCsv(Path path, List<PolicyMetrics> rows) throws IOException {
        try (BufferedWriter w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            w.write("policy,modeled_energy_kwh,sla_miss_rate_pct,logical_migrations,overloaded_host_ticks,"
                    + "active_cpu_utilization_pct,active_host_share_pct,mean_response_sec,"
                    + "on_time_throughput_per_hr,submitted_positive_jobs,on_time_jobs,total_decision_rows\n");
            for (PolicyMetrics r : rows) {
                w.write(String.format(
                        Locale.US,
                        "%s,%.6f,%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%d,%d,%d%n",
                        r.policy().name(),
                        r.modeledEnergyKwh(),
                        r.slaMissRatePct(),
                        r.logicalMigrations(),
                        r.overloadedHostTicks(),
                        r.activeCpuUtilizationPct(),
                        r.activeHostSharePct(),
                        r.meanResponseSec(),
                        r.onTimeThroughputPerHour(),
                        r.submittedPositiveJobs(),
                        r.onTimeJobs(),
                        r.totalDecisionRows()
                ));
            }
        }
    }

    private static void writeTimelineCsv(Path path, List<TimelineRow> rows) throws IOException {
        try (BufferedWriter w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            w.write("policy,tick,energy_kwh,active_hosts,overloaded_hosts,positive_work_jobs,"
                    + "on_time_jobs,sla_misses,logical_migrations,active_cpu_utilization_pct,mean_response_sec\n");
            for (TimelineRow r : rows) {
                w.write(String.format(
                        Locale.US,
                        "%s,%d,%.6f,%d,%d,%d,%d,%d,%d,%.6f,%.6f%n",
                        r.policy().name(),
                        r.tick(),
                        r.energyKwh(),
                        r.activeHosts(),
                        r.overloadedHosts(),
                        r.positiveWorkJobs(),
                        r.onTimeJobs(),
                        r.slaMisses(),
                        r.logicalMigrations(),
                        r.activeCpuUtilizationPct(),
                        r.meanResponseSec()
                ));
            }
        }
    }

    private static void writeDecisionsCsv(Path path, List<DecisionRow> rows) throws IOException {
        try (BufferedWriter w = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            w.write("policy,tick,vm_id,planned_host,actual_host,previous_host,score,migrated,"
                    + "observed_cpu,forecast_cpu,actual_cpu,work_mi,effective_vm_mips,finish_time_s,sla_met\n");
            for (DecisionRow r : rows) {
                String prevStr = r.previousHost() == null ? "" : String.valueOf(r.previousHost());
                String finishStr = r.finishTimeSec() == null ? "" : String.format(Locale.US, "%.6f", r.finishTimeSec());
                String slaStr = r.slaMet() == null ? "" : (r.slaMet() ? "1" : "0");
                w.write(String.format(
                        Locale.US,
                        "%s,%d,%d,%d,%d,%s,%.6f,%d,%.6f,%.6f,%.6f,%d,%.6f,%s,%s%n",
                        r.policy().name(),
                        r.tick(),
                        r.vmId(),
                        r.plannedHost(),
                        r.actualHost(),
                        prevStr,
                        r.score(),
                        r.migrated() ? 1 : 0,
                        r.observedCpu(),
                        r.forecastCpu(),
                        r.actualCpu(),
                        r.workMi(),
                        r.effectiveVmMips(),
                        finishStr,
                        slaStr
                ));
            }
        }
    }

    private static void writeSimulationJson(
            Path path,
            Path forecastCsv,
            double stress,
            double stepSeconds,
            PredictiveWeights weights,
            double hysteresis,
            int tickCount,
            List<PolicyMetrics> metrics
    ) throws IOException {
        Map<String, Object> root = new LinkedHashMap<>();
        root.put("schema_version", "simulation.v1");
        root.put("simulator_version", SIMULATOR_VERSION);
        root.put("forecast_csv", forecastCsv.toString().replace("\\", "/"));
        root.put("step_seconds", stepSeconds);
        root.put("stress_multiplier", stress);
        root.put("hysteresis_threshold", hysteresis);
        root.put("tick_count", tickCount);

        Map<String, Object> wMap = new LinkedHashMap<>();
        wMap.put("energy", weights.energy());
        wMap.put("migration", weights.migration());
        wMap.put("sla_risk", weights.slaRisk());
        wMap.put("utilization", weights.utilization());
        root.put("weights", wMap);

        Map<String, Object> inv = new LinkedHashMap<>();
        inv.put("host_count", HOST_COUNT);
        inv.put("host_slots", HOST_SLOTS);
        inv.put("host_ram_mb", HOST_RAM_MB);
        inv.put("host_bw", HOST_BW);
        inv.put("host_storage_mb", HOST_STORAGE_MB);
        inv.put("logical_budgets_mips", toDoubleList(LOGICAL_BUDGETS));
        inv.put("idle_watts", toDoubleList(IDLE_WATTS));
        inv.put("max_watts", toDoubleList(MAX_WATTS));
        inv.put("sleep_watts", SLEEP_WATTS);
        inv.put("migration_delay_sec", MIGRATION_DELAY_SEC);
        inv.put("migration_energy_kwh", MIGRATION_ENERGY_KWH);
        root.put("host_inventory", inv);

        Map<String, Object> units = new LinkedHashMap<>();
        units.put("modeled_energy_kwh", "kWh");
        units.put("sla_miss_rate_pct", "percent");
        units.put("logical_migrations", "count_not_live");
        units.put("overloaded_host_ticks", "host_tick_pairs");
        units.put("active_cpu_utilization_pct", "percent");
        units.put("active_host_share_pct", "percent");
        units.put("mean_response_sec", "seconds");
        units.put("on_time_throughput_per_hr", "jobs_per_hour");
        root.put("units", units);

        List<Map<String, Object>> policiesList = new ArrayList<>();
        for (PolicyMetrics m : metrics) {
            Map<String, Object> pm = new LinkedHashMap<>();
            pm.put("policy", m.policy().name());
            pm.put("modeled_energy_kwh", m.modeledEnergyKwh());
            pm.put("sla_miss_rate_pct", m.slaMissRatePct());
            pm.put("logical_migrations", m.logicalMigrations());
            pm.put("overloaded_host_ticks", m.overloadedHostTicks());
            pm.put("active_cpu_utilization_pct", m.activeCpuUtilizationPct());
            pm.put("active_host_share_pct", m.activeHostSharePct());
            pm.put("mean_response_sec", m.meanResponseSec());
            pm.put("on_time_throughput_per_hr", m.onTimeThroughputPerHour());
            pm.put("submitted_positive_jobs", m.submittedPositiveJobs());
            pm.put("on_time_jobs", m.onTimeJobs());
            pm.put("total_decision_rows", m.totalDecisionRows());
            policiesList.add(pm);
        }
        root.put("policies", policiesList);

        Files.writeString(path, toJson(root, 0) + "\n", StandardCharsets.UTF_8);
    }

    private static List<Double> toDoubleList(double[] arr) {
        List<Double> list = new ArrayList<>(arr.length);
        for (double v : arr) {
            list.add(v);
        }
        return list;
    }

    private static String toJson(Object obj, int indent) {
        String pad = "  ".repeat(indent);
        String childPad = "  ".repeat(indent + 1);
        if (obj == null) {
            return "null";
        }
        if (obj instanceof String s) {
            return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
        }
        if (obj instanceof Boolean || obj instanceof Integer || obj instanceof Long) {
            return String.valueOf(obj);
        }
        if (obj instanceof Double d) {
            if (d == Math.rint(d) && Math.abs(d) < 1e15) {
                return String.format(Locale.US, "%.1f", d);
            }
            return String.format(Locale.US, "%.6f", d);
        }
        if (obj instanceof Map<?, ?> map) {
            if (map.isEmpty()) {
                return "{}";
            }
            StringBuilder sb = new StringBuilder("{\n");
            int idx = 0;
            for (Map.Entry<?, ?> e : map.entrySet()) {
                sb.append(childPad)
                        .append(toJson(String.valueOf(e.getKey()), 0))
                        .append(": ")
                        .append(toJson(e.getValue(), indent + 1));
                if (++idx < map.size()) {
                    sb.append(",");
                }
                sb.append("\n");
            }
            sb.append(pad).append("}");
            return sb.toString();
        }
        if (obj instanceof List<?> list) {
            if (list.isEmpty()) {
                return "[]";
            }
            StringBuilder sb = new StringBuilder("[\n");
            for (int i = 0; i < list.size(); i++) {
                sb.append(childPad).append(toJson(list.get(i), indent + 1));
                if (i + 1 < list.size()) {
                    sb.append(",");
                }
                sb.append("\n");
            }
            sb.append(pad).append("]");
            return sb.toString();
        }
        return toJson(String.valueOf(obj), 0);
    }
}
