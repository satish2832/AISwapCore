using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// FaceFusion-compatible neural face enhancer (supports gpen_bfr_256 at 256x256 and gfpgan_1.4 at 512x512).
/// Input: NCHW float32 RGB in [-1, 1] aligned to FaceAligner.Ffhq512.
/// Output: NCHW float32 RGB in [-1, 1], converted to HWC CV_32FC3 BGR in [0, 255].
/// </summary>
public sealed class FaceEnhancer
{
    private readonly IInferenceModel _model;
    private readonly string _inputName;
    private readonly TensorData _input;
    private readonly object _gate = new();

    public int Size { get; }

    public FaceEnhancer(IInferenceModel model)
    {
        _model = model;
        var inp = model.Inputs[0];
        _inputName = inp.Name;
        Size = inp.Shape.Length >= 4 && inp.Shape[2] > 0 ? (int)inp.Shape[2] : 256;
        _input = TensorData.Create(1, 3, Size, Size);
    }

    public unsafe Mat Enhance(Mat cropBgr8)
    {
        Mat? resized = null;
        Mat src = cropBgr8;
        if (cropBgr8.Width != Size || cropBgr8.Height != Size)
        {
            resized = new Mat();
            Cv2.Resize(cropBgr8, resized, new Size(Size, Size), 0, 0, InterpolationFlags.Linear);
            src = resized;
        }
        Mat? contiguous = null;
        if (!src.IsContinuous())
        {
            contiguous = src.Clone();
            src = contiguous;
        }

        try
        {
            lock (_gate)
            {
                int plane = Size * Size;
                var buf = _input.Data;
                byte* sp = (byte*)src.Data.ToPointer();
                const float inv = 1f / 127.5f;
                for (int i = 0, p = 0; i < plane; i++, p += 3)
                {
                    buf[i] = sp[p + 2] * inv - 1f;             // R
                    buf[plane + i] = sp[p + 1] * inv - 1f;     // G
                    buf[2 * plane + i] = sp[p] * inv - 1f;     // B
                }

                var outputs = _model.Run(new Dictionary<string, TensorData> { [_inputName] = _input });
                var outData = outputs[0].Data;

                var result = new Mat(Size, Size, MatType.CV_32FC3);
                float* dp = (float*)result.Data.ToPointer();
                for (int i = 0, p = 0; i < plane; i++, p += 3)
                {
                    dp[p] = (Math.Clamp(outData[2 * plane + i], -1f, 1f) * 0.5f + 0.5f) * 255f;     // B
                    dp[p + 1] = (Math.Clamp(outData[plane + i], -1f, 1f) * 0.5f + 0.5f) * 255f;     // G
                    dp[p + 2] = (Math.Clamp(outData[i], -1f, 1f) * 0.5f + 0.5f) * 255f;             // R
                }
                return result;
            }
        }
        finally
        {
            contiguous?.Dispose();
            resized?.Dispose();
        }
    }
}
