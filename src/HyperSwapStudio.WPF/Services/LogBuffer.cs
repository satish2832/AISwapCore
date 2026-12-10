using System.Collections.ObjectModel;
using Serilog.Core;
using Serilog.Events;

namespace HyperSwapStudio.WPF.Services;

/// <summary>Serilog sink that keeps the most recent log lines for the Logs page. Messages are the already-rendered, non-sensitive log text.</summary>
public sealed class LogBuffer : ILogEventSink
{
    private const int Max = 500;
    public ObservableCollection<LogLine> Lines { get; } = new();

    public void Emit(LogEvent e)
    {
        var line = new LogLine(e.Timestamp.LocalDateTime, e.Level.ToString(), e.RenderMessage() + (e.Exception is null ? "" : " — " + e.Exception.GetType().Name + ": " + e.Exception.Message));
        Ui.Post(() => { Lines.Add(line); while (Lines.Count > Max) Lines.RemoveAt(0); });
    }
}

public sealed record LogLine(DateTime Time, string Level, string Message)
{
    public string Text => $"{Time:HH:mm:ss}  {Level,-11} {Message}";
    public string Severity => Level is "Error" or "Fatal" ? "bad" : Level == "Warning" ? "warn" : "";
}
