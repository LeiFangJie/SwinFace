"""可视化推理工具测试：归一化、top-k、1:N 匹配与绘制"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from inference_visualize import (
    normalize,
    topk_probabilities,
    best_match,
    draw_face_result,
)


def main():
    vector = normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-6
    assert np.allclose(vector, [0.6, 0.8])

    top3 = topk_probabilities([0.0, 2.0, 1.0], ["a", "b", "c"], k=3)
    assert [name for name, _ in top3] == ["b", "c", "a"], top3
    assert abs(sum(probability for _, probability in top3) - 1.0) < 1e-5
    assert top3[0][1] > top3[1][1] > top3[2][1]

    templates = [
        ("alice", normalize([1.0, 0.0])),
        ("bob", normalize([0.0, 1.0])),
    ]
    name, score = best_match([0.9, 0.1], templates)
    assert name == "alice" and score > 0.9, (name, score)
    name, _ = best_match([1.0, 1.0], templates, threshold=0.99)
    assert name == "Unknown", name
    assert best_match([1.0, 0.0], []) == (None, None)

    image = np.zeros((120, 160, 3), dtype=np.uint8)
    draw_face_result(image, [10, 40, 80, 110], ["Age: 20", "Gender: Female (0.9)"])
    assert image.sum() > 0

    print("PASS")


if __name__ == "__main__":
    main()
