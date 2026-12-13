# SCHUNK WSG 50 gripper

Reference [wsg50.usda](wsg50.usda) to add the visual gripper to a stage. The default prim is the `/WSG50` Xform. Keep [wsg50_meshes.usdc](wsg50_meshes.usdc), [cell_jaw.usda](cell_jaw.usda), and [tips.usdc](tips.usdc) next to it. The asset uses metres and a Z-up stage. The origin is at the centre of the housing face where the guides come out. The fingers extend along −Z to −0.081 m. The housing extends rearward to +0.0725 m.

Set the existing `xformOp:translate` attributes to open or close the fingers. Let `gap` be the separation of the two slide origins in metres.

| Child Xform | Translation |
| --- | --- |
| `LeftFinger` | `(-gap / 2, 0, 0)` |
| `RightFinger` | `(gap / 2, 0, 0)` |

The repair moves both fingers 5 mm towards the right in the wrist view. A separate transform applies the offset at every opening. The grasp midpoint is 78 mm from the image-left housing edge. The default slide separation is 30 mm. Each bare finger is at least 3 mm back from the former contact plane. The minimum clearance between the bare fingers is therefore 36 mm at this setting. Clearance varies along the finger.

## Select the tips

Stop the simulation. Select `/World/Cell/UF850` in the full cell or `/WSG50` in the standalone asset. In the **Variants** section of the property panel, set **fingerTips** to **FullCover**, **Flush**, **Catalog**, or **Bare**. Both jaws change together. **FullCover** is the default. The cell uses convex decomposition for the removable tip colliders.

The tip meshes come from the three print STL files. After changing a print mesh, run `python gripper_tips.py` and `python build_cell.py` from the cable-sim directory. The physical base screws need a separate fit check. [Front view and hole alignment](print/full-cover-front.png) · [Print fit guide](print/print-fit.md)

## Source and geometry

The housing and guide use the Bullet 3.25 meshes. The table also lists the original catalog finger.

| Part | Source file |
| --- | --- |
| WSG 50-110 housing | [WSG50_110.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/WSG50_110.stl) |
| Sliding guide | [GUIDE_WSG50_110.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/GUIDE_WSG50_110.stl) |
| WSG-FMF grip-force sensor finger | [WSG-FMF.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/WSG-FMF.stl) |

Robotnik Automation SLL published these meshes with a three-clause BSD license. Include [LICENSE.txt](LICENSE.txt) when you copy the asset. It is the license from the Bullet gripper directory. [Upstream notice](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/license.txt)

The conversion kept the source triangle geometry, converted the guides and fingers from millimetres to metres, and set the coordinate axes for this stage. It used the assembly's 23 mm finger mount offset and set the contact surfaces at X = 0 for a closed grip. [Bullet assembly](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/wsg50_one_motor_gripper_new.sdf)

The source housing measures 146 × 50 × 72.5 mm. The cell keeps the original guide and sensor finger. The former contact tip is a separate, inactive mesh named `ContactTip` in `cell_jaw.usda`. The split follows the connected triangles of the tip. It keeps all 1,240 triangles of the finger body and removes the 922 tip triangles from rendering and collision. The bare finger still reaches 81 mm below the housing. [SCHUNK WSG 50 housing drawing](https://d16vz4puxlsxm1.cloudfront.net/asset/076200133045-Prod/document_ktad3k8rud3urcpaehv8ilav3b/WSG%20Catalogue%20chapter.pdf#page=13), [Weiss Robotics sensor fingers](https://weiss-robotics.com/en/sensor-fingers/)
