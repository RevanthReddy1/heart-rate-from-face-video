# Heart rate from face video

FOML course project, Revanth Reddy Ambati, December 2026

A face gets a tiny bit less green with every heartbeat. This project reads the heart rate from that, and asks if a trained model does it better than a fixed formula on people it has never seen. The main dataset is MCD-rPPG: 360 people to train, 120 to choose settings (validation), 120 for the test. One test person had no finger signal, so the test has 119.

Every notebook ran on Kaggle. The printed output of its run is next to it in a `.log` file with the same name. `45` didn't reach its last cell, and `46` needed two runs (see below).

## Where the numbers of the report come from

Average error in beats per minute, front camera, 119 test people.

| Model | Error | Notebook |
|---|---|---|
| POS (best formula), fixed box | 5.44 | `2-planned-test/06-final-test-true-fps-v2` |
| Random forest, fixed box | 3.39 | `2-planned-test/06-final-test-true-fps-v2` |
| POS, face oval | 5.07 | `3-models-on-the-oval/oval-1-four-formulas` |
| Ridge regression | 5.58 | `oval-2-ridge-regression` |
| Nearest neighbours | 5.58 | `oval-3-nearest-neighbours` |
| MLP | 3.99 | `oval-4-mlp` |
| Support vectors, 6,000 readings | 3.54 | `oval-5-support-vectors` |
| Support vectors, all readings | 3.10 | `oval-5b-support-vectors-all-readings` |
| Boosted trees | 3.37 | `oval-6-boosted-trees` |
| Random forest, face oval | 3.13 | `oval-7-forest` |
| Plain CNN | 9.15 | `5-tscan-and-cnn/39-plain-cnn-on-the-oval` |
| TS-CAN | 3.09 | `5-tscan-and-cnn/38-tscan-on-the-oval` |
| RhythmFormer 1, front videos | 1.34 | `4-rhythmformer/28-rhythmformer-test-v3` |
| RhythmFormer 3 (left camera 1.75, right camera 1.74) | 1.05 | `6-final-team/45-final-model-test` |
| My small network (left 1.72, right 3.64) | 1.12 | `6-final-team/45-final-model-test` |
| **My final model** (left 1.39, right 1.55) | **1.08** | `6-final-team/45-final-model-test` |

## The folders, in the order they run

1. **`1-prepare-data`**: `01` downloads a dataset and saves the average face colour and the finger signal. `18`, `18b` and `18d` compare the fixed box with the face oval and save the oval colours. `26` (front) and `35` (sides) save small face videos for the networks.
2. **`2-planned-test`**: `03` trains six kinds of models with 29 settings, `04` trains the first networks, `06` is the test I had planned before opening the test data, repeated with the right frame rate. `07` tries the forest on other datasets.
3. **`3-models-on-the-oval`**: one short notebook per model, simple to complex. Run `oval-1` first, the others need only its output.
4. **`4-rhythmformer`**: `27` trains it, `29` trains the forest it is compared with, `28` tests it. `31` tries other settings, `36` adds the side cameras (RhythmFormer 2 in the report), `37` adds harder videos. The average of `36` and `37` is RhythmFormer 3.
5. **`5-tscan-and-cnn`**: both networks again, on the oval. They need the output of `28`.
6. **`6-final-team`**: `46` trains my small network. `45` joins RhythmFormer 3 with my small network, and tests it on all three cameras.

**About `45`.** The Kaggle run took nine hours, read all 705 videos and saved 36,029 readings. Then it stopped in the results cell, because it didn't find the file `good_finger.csv.gz`. I worked out the averages afterwards from the saved readings, with the code of that cell. The readings are in `45-readings.csv.gz` and the averages in `45-results-from-the-saved-readings.txt`. The log holds only the end of the run, with the error. In the notebook here I changed one line, so that it finds the file.

**About `46`.** I first trained the small network in many small scripts. `46` is the same training written as one notebook. Reading 1,917 videos took nine hours, so the first run reached its time limit after 22 of 40 rounds (`_part1.log`, Kaggle cut off its beginning). The second run went on from there and finished all 40 rounds in 1.9 hours (`_part2.log`). The new network is about as good as my first one. On the 120 validation people it has 1.07 / 1.61 / 3.16 bpm (front, left, right), and the first one 1.09 / 1.70 / 3.02. The report and `45` use the first one, `colours_and_movement.pt`.

In the report the small network has 1.11, 1.67 and 3.68 instead of 1.12, 1.72 and 3.64. Those come from an earlier run.

## How to run

On Kaggle. The inputs are the outputs of earlier notebooks, and the first cell of each notebook lists them. Only four don't have this list:

| Notebook | Inputs |
|---|---|
| `01` | UBFC-rPPG or DLCN attached as a dataset, nothing for the others (internet on) |
| `03` | `01-prepare-mcd`, `01-prepare-rppg10`, `repp utils 5` |
| `04` | `01-prepare-mcd`, `repp utils 4`. Run it with `VARIANT = "V1"` (TS-CAN) and `"V5"` (plain CNN) |
| `06` | `01-prepare-mcd`, `01-prepare-ubfc`, `03-classical-ml-true-fps`, `04-deep-v1`, `04-deep-v5`, `repp utils 5` |

`07` also reads the answers of the networks from an older run, which is not here.

- `01-prepare-data` is one notebook for all datasets. Set `DATASET` at the top. The run with `"MCD"` is called `01-prepare-mcd` in the input lists, and so on.
- `repp utils 5` is a Kaggle dataset with the two files in `shared`: `rppg_utils.py` (the code all notebooks use) and `mcd_true_fps.csv`.
- `repp utils 4` is the same code before I found the wrong frame rates. It is in `shared/before-the-frame-rate-repair`.
- `final team files` is a Kaggle dataset with the files in `6-final-team/final_team_files`.

**The frame rate.** About 30% of the front videos in MCD-rPPG say 24 frames per second but were recorded at 30. I found this late. `01`, `04`, `18`, `18b` and `18d` ran before that, so the errors printed in their logs are off. The colours they save are per frame and stay correct. The networks of `04` were trained before the repair, so I trained them again in `38` and `39`. All numbers in the table have the right frame rate.

## Datasets

They are not here, because they are large and show other people's faces.

| Dataset | Where |
|---|---|
| MCD-rPPG | huggingface.co/datasets/kyegorov/mcd_rppg (`01`, `26`, `35`, `45` and `46` download it) |
| UBFC-rPPG | sites.google.com/view/ybenezeth/ubfcrppg |
| DLCN | kaggle.com/datasets/dalaoplan/rppg-dlcn |
| rPPG-10 | data.mendeley.com/datasets/bx8982xgwt |
| ARPOS | zenodo.org/records/6522389 |

## Notes

**Cleaned up afterwards.** I took a dataset that isn't in my report out of `01` and `07`. `07` ran again after that and gave the same numbers. `01` didn't run again, so its logs come from the longer version. The steps for the datasets here are the same in both.

RhythmFormer is by Zou et al. (github.com/zizheng-guo/RhythmFormer, MIT licence), rewritten shorter. `THIRD_PARTY.md` has all credits.
