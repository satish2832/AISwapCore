using System.Numerics;
using HyperSwapStudio.Core.Interfaces;
using HyperSwapStudio.Core.Models;
using OpenCvSharp;

namespace HyperSwapStudio.AI.Faces;

/// <summary>SCRFD 2.5g face detector. Decoding follows FaceFusion 3.3.0 detect_with_scrfd.</summary>
public sealed class ScrfdFaceDetector : IFaceDetector
{
    private static readonly int[] Strides = { 8, 16, 32 };
    private const int AnchorsPerCell = 2;
    private const float NmsThreshold = 0.4f;

    private readonly IInferenceModel _model;
    private readonly int _size;
    private readonly TensorData _input;
    private readonly string _inputName;
    private readonly object _gate = new();

    public ScrfdFaceDetector(IInferenceModel model, int size = 640)
    {
        if (size % 32 != 0 || size < 160) throw new ArgumentOutOfRangeException(nameof(size), "Detector size must be a multiple of 32 and >= 160.");
        _model = model;
        _size = size;
        _inputName = model.Inputs[0].Name;
        _input = TensorData.Create(1, 3, size, size);
    }

    public IReadOnlyList<DetectedFace> Detect(Mat bgr, float minScore)
    {
        if (bgr.Empty() || bgr.Type() != MatType.CV_8UC3) throw new ArgumentException("Expected a non-empty 8-bit BGR frame.", nameof(bgr));
        lock (_gate)
        {
            Mat? resized = null;
            try
            {
                Mat src = bgr;
                if (bgr.Height > _size || bgr.Width > _size)
                {
                    double s = Math.Min((double)_size / bgr.Height, (double)_size / bgr.Width);
                    resized = new Mat();
                    Cv2.Resize(bgr, resized, new Size((int)(bgr.Width * s), (int)(bgr.Height * s)));
                    src = resized;
                }
                float ratioW = (float)bgr.Width / src.Width, ratioH = (float)bgr.Height / src.Height;
                FillInput(src);

                var outputs = _model.Run(new Dictionary<string, TensorData> { [_inputName] = _input });
                var boxes = new List<FaceBox>(); var scores = new List<float>(); var kps = new List<Vector2[]>();

                for (int level = 0; level < Strides.Length; level++)
                {
                    int stride = Strides[level];
                    var sc = outputs[level].Data; var bx = outputs[level + 3].Data; var lm = outputs[level + 6].Data;
                    int cells = _size / stride;
                    for (int i = 0; i < sc.Length; i++)
                    {
                        if (sc[i] < minScore) continue;
                        int cell = i / AnchorsPerCell;
                        float ax = (cell % cells) * stride, ay = (cell / cells) * stride;
                        boxes.Add(new FaceBox(
                            (ax - bx[i * 4] * stride) * ratioW, (ay - bx[i * 4 + 1] * stride) * ratioH,
                            (ax + bx[i * 4 + 2] * stride) * ratioW, (ay + bx[i * 4 + 3] * stride) * ratioH));
                        scores.Add(sc[i]);
                        var pts = new Vector2[5];
                        for (int j = 0; j < 5; j++)
                            pts[j] = new Vector2((ax + lm[i * 10 + j * 2] * stride) * ratioW, (ay + lm[i * 10 + j * 2 + 1] * stride) * ratioH);
                        kps.Add(pts);
                    }
                }
                return Nms(boxes, scores, kps);
            }
            finally { resized?.Dispose(); }
        }
    }

    private unsafe void FillInput(Mat src)
    {
        int plane = _size * _size;
        var buf = _input.Data;
        Array.Fill(buf, -127.5f / 128f); // padding is zero pixels before normalisation, as in the reference
        byte* basePtr = (byte*)src.Data.ToPointer();
        long step = src.Step();
        int srcH = src.Height, srcW = src.Width;
        for (int y = 0; y < srcH; y++)
        {
            byte* row = basePtr + y * step;
            int o = y * _size;
            for (int x = 0; x < srcW; x++)
            {
                byte* p = row + x * 3;
                buf[o + x] = (p[0] - 127.5f) / 128f;               // B
                buf[plane + o + x] = (p[1] - 127.5f) / 128f;       // G
                buf[2 * plane + o + x] = (p[2] - 127.5f) / 128f;   // R
            }
        }
    }

    private static IReadOnlyList<DetectedFace> Nms(List<FaceBox> boxes, List<float> scores, List<Vector2[]> kps)
    {
        var order = Enumerable.Range(0, boxes.Count).OrderByDescending(i => scores[i]).ToList();
        var keep = new List<DetectedFace>();
        var suppressed = new bool[boxes.Count];
        foreach (var i in order)
        {
            if (suppressed[i]) continue;
            var b = boxes[i];
            if (b.X2 < b.X1) b = new FaceBox(b.X2, b.Y1, b.X1, b.Y2);
            if (b.Y2 < b.Y1) b = new FaceBox(b.X1, b.Y2, b.X2, b.Y1);
            keep.Add(new DetectedFace(b, scores[i], kps[i]));
            foreach (var j in order) if (!suppressed[j] && j != i && boxes[i].IoU(boxes[j]) > NmsThreshold) suppressed[j] = true;
        }
        return keep;
    }
}

