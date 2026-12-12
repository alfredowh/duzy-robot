# SCHUNK WSG 50 gripper

Reference [wsg50.usda](wsg50.usda) to add the visual gripper to a stage. The default prim is the `/WSG50` Xform. Keep [wsg50_meshes.usdc](wsg50_meshes.usdc) next to it. The asset uses metres and a Z-up stage. The origin is at the centre of the housing face where the guides come out. The fingers extend along −Z to −0.081 m. The housing extends rearward to +0.0725 m.

Set the existing `xformOp:translate` attributes to open or close the fingers. Let `gap` be the distance in metres between the facing contact surfaces.

| Child Xform | Translation |
| --- | --- |
| `LeftFinger` | `(-gap / 2, 0, 0)` |
| `RightFinger` | `(gap / 2, 0, 0)` |

The default gap is 0.030 m. The offline OpenUSD check confirmed gaps of 0, 12, 30 and 50 mm. The asset includes geometry and materials for visual use.

## Source and geometry

The geometry comes from these three files in the Bullet 3.25 release.

| Part | Source file |
| --- | --- |
| WSG 50-110 housing | [WSG50_110.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/WSG50_110.stl) |
| Sliding guide | [GUIDE_WSG50_110.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/GUIDE_WSG50_110.stl) |
| WSG-FMF grip-force sensor finger | [WSG-FMF.stl](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/meshes/WSG-FMF.stl) |

Robotnik Automation SLL published these meshes with a three-clause BSD license. Include [LICENSE.txt](LICENSE.txt) when you copy the asset. It is the license from the Bullet gripper directory. [Upstream notice](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/license.txt)

The conversion kept the source triangle geometry, converted the guides and fingers from millimetres to metres, and set the coordinate axes for this stage. It used the assembly's 23 mm finger mount offset and set the contact surfaces at X = 0 for a closed grip. [Bullet assembly](https://raw.githubusercontent.com/bulletphysics/bullet3/3.25/data/gripper/wsg50_one_motor_gripper_new.sdf)

The source housing measures 146 × 50 × 72.5 mm. The source finger height is 73 mm. These meshes describe the catalog model. The surface finishes are estimates. Check the adapter, cables, and finger inserts against the cell to confirm its configuration. [SCHUNK WSG 50 housing drawing](https://d16vz4puxlsxm1.cloudfront.net/asset/076200133045-Prod/document_ktad3k8rud3urcpaehv8ilav3b/WSG%20Catalogue%20chapter.pdf#page=13), [Weiss Robotics sensor fingers](https://weiss-robotics.com/en/sensor-fingers/)
