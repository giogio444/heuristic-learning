# Sources and acknowledgments

The [MIT license](../LICENSE) applies to the original software. Third-party models, robot designs, data and third-party material visible in the demonstration videos retain their respective terms. No model weights, raw video datasets or robot meshes are distributed as standalone assets.

## Method

Jiayi Weng introduced the approach in [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/). We followed the [revised ImageNet exploration procedure](https://trinkle23897.github.io/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md). The [pen-spinning demonstration](https://trinkle23897.github.io/beating-neural-nets/figures/pen-spin.mp4?v=11) inspired the presentation of our videos.

## Camera motion and video sources

- **Bonn RGB-D Dynamic Dataset.** Emanuele Palazzolo, Jens Behley, Philipp Lottes, Philippe Giguère and Cyrill Stachniss. [ReFusion: 3D Reconstruction in Dynamic Environments for RGB-D Cameras Exploiting Residuals](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/), IROS 2019. The camera video shows resized excerpts from balloon2 and crowd2 with pose visualizations. The benchmark strip includes thumbnails from all three datasets.
- **TUM RGB-D.** Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard and Daniel Cremers. [A Benchmark for the Evaluation of RGB-D SLAM Systems](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download), IROS 2012. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Thumbnails were cropped and resized.
- **Wild-SLAM MoCap.** [WildGS-SLAM project and authors](https://wildgs-slam.github.io/) · [dataset card](https://huggingface.co/datasets/gradient-spaces/Wild-SLAM) · [Apache 2.0 license copy](Apache-2.0.txt). The demo uses cropped and resized thumbnails.
- **Comparisons.** [GLOMAP](https://demuc.de/papers/pan2024glomap.pdf), [DROID-SLAM in the Wild](https://arxiv.org/abs/2603.19076), [WildPose](https://github.com/GradientSpaces/WildPose). The trajectory plots show the two systems' estimates after alignment to the same reference.

## Robotics

- The data used in the CMU examples was obtained from [the CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/). The database was created with funding from NSF EIA-0196217. The video shows simulated robot motions derived from CMU 88_11 and 06_07. The wider evaluation also uses [100STYLE](https://www.ianxmason.com/100style/).
- [EMR](https://github.com/Beat-in-our-hearts/EMR/releases/tag/v0.2.10) provides evaluation interfaces and the comparison retargeter. The G1 video uses a Unitree G1 model, [MuJoCo](https://github.com/google-deepmind/mujoco) and [NVIDIA GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC/tree/6733128a3d8a523b1418b06bca3cdf61c8b0987f). The H2 comparison uses TRACE.
- The planners use [VAMP](https://github.com/KavrakiLab/vamp) headers and robot models. Comparisons include [pRRTC](https://arxiv.org/abs/2503.06757) on MotionBenchMaker and [TOPPRA](https://github.com/hungpham2511/toppra) for time parameterization. See the [build guide](../planning/README.md) for external components.

The planning video renders a simplified Baxter using [paths](../evidence/shelf.json) from the [compact planner](../compact/baxter.cpp) and [pRRTC](https://github.com/CoMMALab/pRRTC/tree/6a516f73438f3ff6f06206d01be1bc9afb84670a) on the same generated shelf. The timing and success counts come from MotionBenchMaker.

## Multi-object tracking

The tracking demo uses cropped, silent excerpts of sequences 0007 and 0030 from [DanceTrack](https://github.com/DanceTrack/DanceTrack), *DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion*, Peize Sun et al., CVPR 2022. We added tracker outputs, captions and a slow-motion replay for research illustration. The authors release the annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rights to the footage remain with the original creators.

- [DanceTrack](https://github.com/DanceTrack/DanceTrack) and [SportsMOT](https://github.com/MCG-NJU/SportsMOT) provide benchmark sequences. Shared inputs come from [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) and, for appearance-enabled comparisons, [OSNet](https://github.com/KaiyangZhou/deep-person-reid).
- [TDLP-bbox](https://arxiv.org/abs/2512.22105), [SparseTrack](https://github.com/hustvl/SparseTrack), [ARC-SORT](https://github.com/Athlitix/arcsort) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) provide comparison methods and evaluation tools.
