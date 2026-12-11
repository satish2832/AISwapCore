using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// 19-class CelebAMask-HQ semantic face/head/hair parser (FaceFusion bisenet_resnet_34, 512x512).
/// Used by LivePortraitEngine to composite the animated head + hair + ears + neck directly onto the original live video background.
/// </summary>
public sealed class FaceParser
{
    public const int Size = 512;
    private readonly IInferenceModel _model;
    private readonly string _inputName;
    private readonly TensorData _input;
    private readonly object _gate = new();

    public FaceParser(IInferenceModel model)
    {
        _model = model;
        _inputName = model.Inputs[0].Name;
        _input = TensorData.Create(1, 3, Size, Size);
    }

    /// <summary>
    /// Returns a clean 512x512 CV_8UC1 binary mask (0 or 255) of the head (skin, brows, eyes, glasses, ears, nose, mouth, hair, hat,
    /// and optionally neck), keeping only the largest connected component so stray background specks are eliminated.
    /// </summary>
    public unsafe Mat ParseHeadHairMask(Mat cropBgr8, bool includeNeck = true)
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
        if (!src.IsContinuous()) { contiguous = src.Clone(); src = contiguous; }

        try
        {
            int plane = Size * Size;
            IReadOnlyList<TensorData> outputs;
            lock (_gate)
            {
                var buf = _input.Data;
                byte* sp = (byte*)src.Data.ToPointer();
                for (int i = 0, p = 0; i < plane; i++, p += 3)
                {
                    buf[i] = (sp[p + 2] * (1f / 255f) - 0.485f) / 0.229f;             // R
                    buf[plane + i] = (sp[p + 1] * (1f / 255f) - 0.456f) / 0.224f;     // G
                    buf[2 * plane + i] = (sp[p] * (1f / 255f) - 0.406f) / 0.225f;     // B
                }
                outputs = _model.Run(new Dictionary<string, TensorData> { [_inputName] = _input });
            }

            var logits = outputs[0].Data;
            var raw = new Mat(Size, Size, MatType.CV_8UC1);
            try
            {
                byte* dst = (byte*)raw.Data.ToPointer();
                for (int i = 0; i < plane; i++)
                {
                    int bestC = 0;
                    float bestV = logits[i];
                    for (int c = 1; c < 19; c++)
                    {
                        float v = logits[c * plane + i];
                        if (v > bestV) { bestV = v; bestC = c; }
                    }
                    // 0=bg, 1..13=face/ears/eyes/nose/mouth, 14=neck, 15=necklace, 16=cloth, 17=hair, 18=hat
                    bool keep = (bestC >= 1 && bestC <= 13) || bestC == 17 || bestC == 18 || (includeNeck && (bestC == 14 || bestC == 15));
                    dst[i] = keep ? (byte)255 : (byte)0;
                }

                // Close tiny internal pinholes (e.g., hair/eye boundary)
                using (var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(5, 5)))
                    Cv2.MorphologyEx(raw, raw, MorphTypes.Close, k);

                // Keep only the largest connected component to eliminate stray background islands
                using var labels = new Mat();
                using var stats = new Mat();
                using var centroids = new Mat();
                int count = Cv2.ConnectedComponentsWithStats(raw, labels, stats, centroids);
                if (count <= 1) return raw;

                int bestLabel = 1;
                int bestArea = -1;
                for (int lbl = 1; lbl < count; lbl++)
                {
                    int area = stats.At<int>(lbl, (int)ConnectedComponentsTypes.Area);
                    if (area > bestArea) { bestArea = area; bestLabel = lbl; }
                }

                var clean = new Mat(Size, Size, MatType.CV_8UC1);
                Cv2.Compare(labels, new Scalar(bestLabel), clean, CmpTypes.EQ);
                raw.Dispose();
                return clean;
            }
            catch
            {
                raw.Dispose();
                throw;
            }
        }
        finally
        {
            contiguous?.Dispose();
            resized?.Dispose();
        }
    }
}
