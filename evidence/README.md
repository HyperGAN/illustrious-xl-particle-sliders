# One-update native response proof

The matched pair below uses the prompt “anime illustration, one adult navigator wearing a blue jacket, standing on a ship deck, open sea, daylight”, seed 67, 768 px and 20 Euler intervals. The left image has strength zero and the right image has strength one. Both original PNGs replayed byte for byte in a separate process after RAW reload.

![Navigator with the slider off and on](navigator.jpg)

The held-out lighthouse keeper and dock worker were rendered with the settings in each column. Scoring gave half a point for a tricorn and half for a red captain’s coat. Both cues were absent in all eight outputs. Each schedule therefore had an equal-case ON-minus-OFF gain of zero. Visual inspection found an intact scene and a single figure in each image. Constant strength remains the fallback for this RAW.

![Two held-out subjects under all three schedules and OFF](schedules.jpg)

The initial FP16 attempt completed one optimizer step. Only the particle bank moved, all output projections stayed at zero, and the response check failed. The BF16 run used a separate cohort. [Run identities, schedule gains and output hashes](proof.json)
