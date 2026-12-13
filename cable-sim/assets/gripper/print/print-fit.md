# WSG 50 printable finger tips

Import the STL in millimetres at 100% scale. Each file contains one part. Use two copies of the chosen design for a pair. The gripping face is down in the print files. The teal parts in the preview are the printed parts.

| STL | Size in mm | Fit |
| --- | --- | --- |
| catalog-contact-tip.stl | 20.00 × 19.93 × 10.40 | Exact export of the separated 922-triangle catalog tip, including the grip groove, screw recess and rear locating feature. |
| flush-flat-tip.stl | 19.50 × 19.50 × 5.00 | Flat circular insert. Its back seats on the distal mounting face. Its front is flush with the adjacent finger surface. |
| full-length-flat-cover.stl | 30.00 × 70.35 × 8.00 overall | Flat 3.00 mm contact plate with a rounded nose and a flared base. A 5.00 mm rear boss fills the tip recess. Two 0.80 mm rear pads support the base. |

The print files use 3.40 mm through holes and 90° countersinks, 6.60 mm wide and 1.60 mm deep. The two base slots are too narrow for the DIN 912 M4 × 12 screws that Weiss specifies for the finger-to-guide joint. The full cover is a simulation and fit-study part. The hardware mounting method and sensor response with a cover that bridges the finger and guide are unverified. [Weiss WSG-FMF drawing and mounting instructions](https://weiss-robotics.com/en/sensor-fingers/)

The base screws are 21.00 mm apart in the CAD. The base slots in the cover span both CAD hole axes, 54.50 and 55.60 mm from the distal screw along the finger. Each through slot is 3.40 × 4.50 mm. The long cover adds 3.00 mm to the face of each finger, so a pair reduces the opening by 6.00 mm compared with the short flush tips.

Offline checks passed for closed surfaces, consistent face orientation, a single connected solid per file, screw openings, and fit to the catalog finger and sliding guide. No part has been printed or fitted to the physical gripper.

The Weiss drawing gives a base pitch of 21.00 ± 0.03 mm and a tip-to-base distance of 55.70 mm. The cover seats on the side lands and bridges a centre recess. At one section the recess is 10.50 mm deep. The outer edges of the two rear pads touch the guide shoulders at nominal size. This gives zero lateral allowance for print or mounting error at those edges. [Straight-on view](full-cover-front.png)
