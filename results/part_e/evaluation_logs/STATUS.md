# Frozen held-out evaluation

All three reduced-rate runs succeeded. Google Cloud reported the original VM as TERMINATED after all 70 transferred files passed their remote SHA-256 list. See the sanitized historical vm-status.json and vm-stop.log. The first composition attempt failed because Hydra parsed the equals signs in the checkpoint filename. It stopped before running any model. Its diagnostic evidence is under heldout-final-v2/. The successful attempt quoted the paths and used separate rate-specific output directories under heldout-final-v2-r1/.

The original launcher logged an explicit checkpoint-load path. The printed best_checkpoint field is empty during an evaluation-only run because the new checkpoint callback did not select or save a model. Each loaded path and SHA-256 match the corresponding original validation-selected file, and all hashes were identical before and after inference. The replay validation CER exactly matches the archived value at all three rates.

Each held-out run tested one complete recording in one batch. The recording SHA-256 matches the original subject archive. The observed test CERs are preserved to the full precision emitted in the original metric logs. Standard edit counts were recovered by finding the integers whose rates reproduce each logged float32 value for the 4,627-character full-session reference. The source computes editops in prediction-to-reference order. The CSV retains the raw IER and DER fields and maps their counts and rates into standard reference-to-prediction usage. Predicted lengths are the reference length plus standard insertions minus standard deletions.

The historical 2 kHz result is a separate Part B measurement. Its original checkpoint path and full-precision test CER come from the historical Part B CSV.
