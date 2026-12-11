using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>
/// 19-class CelebAMask-HQ semantic face/head/hair parser (FaceFusion bisenet_resnet_34 / bisenet_resnet_18, 512x512).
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
    public Mat ParseHeadHairMask(Mat cropBgr8, bool includeNeck = true)
    {
        var (head, neck) = ParseHeadAndNeck(cropBgr8);
        if (!includeNeck) { neck.Dispose(); return head; }
        using (neck)
        {
            Cv2.BitwiseOr(head, neck, head);
            return KeepLargestComponent(head);
        }
    }

    /// <summary>
    /// Parses a 512x512 aligned head crop into separate clean binary masks:
    /// HeadMask (face, ears, glasses, hair, hat — largest component) and NeckMask (neck &amp; necklace only, excluding clothing).
    /// Separating neck lets the compositor apply a soft bottom fade into the live shirt/collar while keeping hair edges crisp.
    /// </summary>
    public unsafe (Mat HeadMask, Mat NeckMask) ParseHeadAndNeck(Mat cropBgr8)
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
            var rawHead = new Mat(Size, Size, MatType.CV_8UC1);
            var rawNeck = new Mat(Size, Size, MatType.CV_8UC1);
            try
            {
                byte* dh = (byte*)rawHead.Data.ToPointer();
                byte* dn = (byte*)rawNeck.Data.ToPointer();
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
                    bool isHead = (bestC >= 1 && bestC <= 13) || bestC == 17 || bestC == 18;
                    bool isNeck = bestC == 14 || bestC == 15;
                    dh[i] = isHead ? (byte)255 : (byte)0;
                    dn[i] = isNeck ? (byte)255 : (byte)0;
                }

                using (var k = Cv2.GetStructuringElement(MorphShapes.Ellipse, new Size(5, 5)))
                {
                    Cv2.MorphologyEx(rawHead, rawHead, MorphTypes.Close, k);
                    Cv2.MorphologyEx(rawNeck, rawNeck, MorphTypes.Close, k);
                }

                var cleanHead = KeepLargestComponent(rawHead);
                return (cleanHead, rawNeck);
            }
            catch
            {
                rawHead.Dispose();
                rawNeck.Dispose();
                throw;
            }
        }
        finally
        {
            contiguous?.Dispose();
            resized?.Dispose();
        }
    }

    private static Mat KeepLargestComponent(Mat binaryIn)
    {
        using var labels = new Mat();
        using var stats = new Mat();
        using var centroids = new Mat();
        int count = Cv2.ConnectedComponentsWithStats(binaryIn, labels, stats, centroids);
        if (count <= 1) return binaryIn;

        int bestLabel = 1;
        int bestArea = -1;
        for (int lbl = 1; lbl < count; lbl++)
        {
            int area = stats.At<int>(lbl, (int)ConnectedComponentsTypes.Area);
            if (area > bestArea) { bestArea = area; bestLabel = lbl; }
        }

        var clean = new Mat(binaryIn.Rows, binaryIn.Cols, MatType.CV_8UC1);
        Cv2.Compare(labels, new Scalar(bestLabel), clean, CmpTypes.EQ);
        binaryIn.Dispose();
        return clean;
    }
}
