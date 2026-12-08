# ARX X5 model

`X5A.urdf` and the meshes are the ARX X5 arm of the RoboDojo benchmark. They come from the Hugging Face dataset
[RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) at revision
`7289160159f99f9a65d3dc56921b053e14676326`, the revision that `simulator/robodojo/launcher.py` pins, under
`Assets/Robots/x5/`. The dataset card states the licence `apache-2.0`. `LICENSE` holds the text of the Apache License,
Version 2.0. The source files carry no copyright notice and no licence header.

The same files are in `embodiments/ARX-X5/` of the Hugging Face dataset
[TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0), under the MIT licence. The
URDF and the nine STL meshes are identical byte for byte. The URDF is a SolidWorks export of the arm. The X5 URDF that
ARX publishes in [ARXroboticsX/ARX_X5](https://github.com/ARXroboticsX/ARX_X5), under the BSD 3-Clause licence, has
the same six arm joints with origins up to 4 mm apart, and no fingers.

- `X5A.urdf` is `Assets/Robots/x5/X5A.urdf`.
- `base_link.stl` and `link1.stl` to `link8.stl` come from `Assets/Robots/x5/meshes`.

Changes from the source:

- The URDF and the meshes are in one directory. Each mesh `filename` is the file name only, with the extension `.stl`.
- The links `camera_base` and `camera` have no visual. Their glTF meshes are not in this directory.
- The URDF has LF line ends and no trailing spaces.
- Quadric decimation takes `base_link.stl` from 32,224, `link2.stl` from 87,076 and `link3.stl` from 21,052 triangles
  to 20,000 each. This keeps each file below the 1000 KB limit of the repository. The other meshes are copied without
  change.

## The `gripper` site

`models.bundled_arx_x5_model()` adds the link `gripper` to `link6`, 149.3 mm along x and 0.9 mm along -z of `link6`.
That is the middle of the two flat inner faces of the fingers `link7` and `link8` at the joint value 0, where the faces
are 0.8 mm apart. The z axis of `gripper` is the approach axis, x of `link6`. The fingers close along its y axis, y of `link6`.

RoboDojo measures and drives each arm at `link6` (`models.ARX_X5_FLANGE_FRAME`).
