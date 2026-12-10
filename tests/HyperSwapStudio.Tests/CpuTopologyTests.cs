using HyperSwapStudio.AI.InferenceProviders;

namespace HyperSwapStudio.Tests;

public class CpuTopologyTests
{
    [Fact]
    public void Split_SeparatesPerformanceFromEfficiencyCores()
    {
        // 4 P-cores with hyper-threading (8 logical) + 8 E-cores, like an i5-1350P
        var cpus = Enumerable.Range(0, 8).Select(i => (i, 1)).Concat(Enumerable.Range(8, 8).Select(i => (i, 0))).ToList();
        var (perf, eff) = CpuTopology.Split(cpus);
        Assert.Equal(Enumerable.Range(0, 8), perf);
        Assert.Equal(Enumerable.Range(8, 8), eff);
    }

    [Fact]
    public void Split_HomogeneousOrMultiGroup_ReturnsNothing_SoNoPinningHappens()
    {
        Assert.Empty(CpuTopology.Split(Enumerable.Range(0, 8).Select(i => (i, 0)).ToList()).perf);
        Assert.Empty(CpuTopology.Split(new List<(int, int)>()).perf);
        Assert.Empty(CpuTopology.Split(Enumerable.Range(0, 4).Select(i => (i, i % 2)).ToList(), multiGroup: true).perf);
    }

    [Theory]
    [InlineData(8, 8, "1;2;3;4;5;6;7")]
    [InlineData(4, 8, "1;2;3")]
    [InlineData(16, 8, "1;2;3;4;5;6;7")]   // cannot exceed the cores in the pool
    [InlineData(0, 4, "1;2;3")]            // 0 = use the whole pool
    public void BuildAffinities_GivesEachWorkerADistinctCore_AndLeavesTheCallerUnpinned(int requested, int poolSize, string expected)
    {
        var (threads, aff) = CpuTopology.BuildAffinities(requested, Enumerable.Range(0, poolSize).ToArray());
        Assert.Equal(expected, aff);
        Assert.Equal(aff!.Split(';').Length + 1, threads);
    }

    [Fact]
    public void BuildAffinities_TinyPoolOrOneThread_DoesNotPin()
    {
        Assert.Null(CpuTopology.BuildAffinities(4, new[] { 0 }).affinities);
        Assert.Null(CpuTopology.BuildAffinities(1, new[] { 0, 1, 2 }).affinities);
    }

    [Fact]
    public void RealTopology_IsConsistent()
    {
        var p = CpuTopology.PerformanceProcessors;
        var e = CpuTopology.EfficiencyProcessors;
        Assert.Empty(p.Intersect(e));
        Assert.All(p.Concat(e), i => Assert.InRange(i, 0, Environment.ProcessorCount - 1));
        Assert.Equal(p.Count == 0, e.Count == 0);
    }
}
