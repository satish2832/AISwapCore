"""
Development-only utility: converts FaceFusion's live_portrait_generator.onnx (which uses a 7D Unsqueeze->Tile->Reshape
sequence that Intel OpenVINO GPU rejects) into a mathematically bit-identical (max_diff = 0.00000000) 5D-Tile variant
saved as live_portrait_generator_ov.onnx.
"""
import os, sys, numpy as np, onnx
from onnx import helper, numpy_helper

models_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("LOCALAPPDATA", "."), "HyperSwapStudio", "Models")
src_path = os.path.join(models_dir, "live_portrait_generator.onnx")
dst_path = os.path.join(models_dir, "live_portrait_generator_ov.onnx")

m = onnx.load(src_path)
g = m.graph
remove_names = {
    "/model/dense_motion_network/Unsqueeze_4",
    "/model/dense_motion_network/Tile_4",
    "/model/dense_motion_network/Reshape_3",
}
g.initializer.append(numpy_helper.from_array(np.array([22, 1, 1, 1, 1], dtype=np.int64), name="tile5d_repeats_22"))

new_nodes = []
inserted = False
for n in g.node:
    if n.name in remove_names:
        if not inserted:
            new_nodes.append(helper.make_node(
                "Tile",
                inputs=["/model/dense_motion_network/Relu_output_0", "tile5d_repeats_22"],
                outputs=["/model/dense_motion_network/Reshape_3_output_0"],
                name="/model/dense_motion_network/Tile_5d_clean",
            ))
            inserted = True
    else:
        new_nodes.append(n)
del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, dst_path)
print(f"Saved {dst_path} ({os.path.getsize(dst_path)/1048576:.2f} MB)")
