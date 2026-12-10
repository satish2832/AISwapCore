using System.Windows;
using Microsoft.Win32;

namespace HyperSwapStudio.WPF.Services;

public interface IDialogService
{
    bool Confirm(string title, string message);
    void Info(string title, string message);
    void Error(string title, string message);
    string? PickImage();
    string? PickVideo();
    string? PickFolder(string? initial);
}

public sealed class DialogService : IDialogService
{
    private static Window? Owner => WpfApp.Current?.MainWindow;
    public bool Confirm(string title, string message) => MessageBox.Show(Owner!, message, title, MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes;
    public void Info(string title, string message) => MessageBox.Show(Owner!, message, title, MessageBoxButton.OK, MessageBoxImage.Information);
    public void Error(string title, string message) => MessageBox.Show(Owner!, message, title, MessageBoxButton.OK, MessageBoxImage.Error);
    public string? PickImage()
    {
        var d = new OpenFileDialog { Title = "Choose a source face image", Filter = "Images|*.jpg;*.jpeg;*.png;*.bmp;*.webp|All files|*.*" };
        return d.ShowDialog() == true ? d.FileName : null;
    }
    public string? PickVideo()
    {
        var d = new OpenFileDialog { Title = "Choose a test video", Filter = "Video|*.mp4;*.avi;*.mov;*.mkv|All files|*.*" };
        return d.ShowDialog() == true ? d.FileName : null;
    }
    public string? PickFolder(string? initial)
    {
        var d = new OpenFolderDialog { Title = "Choose a folder", InitialDirectory = initial };
        return d.ShowDialog() == true ? d.FolderName : null;
    }
}

