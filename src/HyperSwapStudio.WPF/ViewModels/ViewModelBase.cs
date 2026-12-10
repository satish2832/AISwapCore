using CommunityToolkit.Mvvm.ComponentModel;

namespace HyperSwapStudio.WPF.ViewModels;

public abstract class ViewModelBase : ObservableObject
{
    public abstract string Title { get; }
    /// <summary>Called each time the page is shown so it can re-read persisted settings.</summary>
    public virtual void OnNavigatedTo() { }
}

public sealed record ProfilesChangedMessage;
