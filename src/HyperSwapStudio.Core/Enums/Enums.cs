namespace HyperSwapStudio.Core.Enums;

public enum InferenceMode { Auto, Cpu, DirectMl, OpenVino, NvidiaGpu }
public enum ProviderKind { Cpu, DirectMl, OpenVino, Cuda }
public enum PerformancePreset { LowLatency, Balanced, Quality }
public enum FaceSelectionMode { Largest, CenterMost, All }
public enum CameraState { Disconnected, Connecting, Streaming, Recovering, Failed }
public enum EngineState { NotInitialized, Initializing, Ready, Faulted }
public enum ObsConnectionState { Disconnected, Connecting, Connected, Failed }
public enum PipelineState { Stopped, Starting, Running, Stopping, Faulted }
