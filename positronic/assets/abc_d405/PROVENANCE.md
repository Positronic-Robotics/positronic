# ABC wrist D405 mesh

`d405.stl` is the RealSense D405 case of ABC's YAM model, `abc_sim/models/assets/i2rt_yam/assets/d405.stl` of
[amazon-far/abc](https://github.com/amazon-far/abc) at commit `6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0`, under the
Apache License 2.0 in `LICENSE`. ABC's scenes draw it on each wrist and above the table.

Changes from the source:

- Quadric decimation takes the mesh from 24,844 to 20,000 triangles. This keeps the file below the 1000 KB limit of
  the repository. The largest move of a source vertex to the new surface is 0.6 mm. The case is 42 x 42 x 23 mm.
