namespace HyperSwapStudio.Core.Exceptions;

public class HyperSwapException : Exception
{
    public HyperSwapException(string message, Exception? inner = null) : base(message, inner) { }
}
public sealed class ModelMissingException(string message) : HyperSwapException(message);
public sealed class ModelIncompatibleException(string message, Exception? inner = null) : HyperSwapException(message, inner);
public sealed class ProviderUnavailableException(string message, Exception? inner = null) : HyperSwapException(message, inner);
public sealed class FaceNotFoundException(string message) : HyperSwapException(message);
public sealed class ProfileValidationException(string message) : HyperSwapException(message);
public sealed class ObsException(string message, Exception? inner = null) : HyperSwapException(message, inner);
