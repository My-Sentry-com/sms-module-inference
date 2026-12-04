# SMS fraud detector: false-alarm test on genuine business texts

**Audience:** leadership · **Test date:** 3 December 2026, repeated 4 December 2026 with a newer model version (see the [addendum](#addendum-4-december-2026-newer-model-version)) · **Companion:** [developer report](2026-12-03_false_alarm_test_developers.md)

## Bottom line

We tested the current fraud detector on 49 genuine text messages from legitimate businesses, including retailers, mobile carriers, banks, transit and sign-in codes. **It labelled 41 of them (84%) as fraud.**

The model is not ready to warn seniors about their real messages. The cause is in how the model was trained and what it was taught to look for, not in the software that runs it. **A settings change will not fix it; it needs another training cycle.**

A newer model version, trained on 3 December, gave the same result: **40 of 49 flagged (82%)**. It is a retune, not a fix (see the addendum).

## What we tested

- **Messages:** 49 real texts that people received from legitimate businesses, with personal details masked. All are genuine; none is a scam.
- **Model:** the current trained model (2 December 2026), which uses Claude to read each message. It ran with the same settings it was trained with.
- **Limit:** this test measures **false alarms only**. It says nothing about how many scams the model catches, because it contained no scams.

**Model files behind each result.** Each model version is a pair of files: the trained model (`.pkl`) and its manifest (`.json`), which describes it. Both runs used the same message file.

| Result | Model version | Model file | Manifest file | Run folder |
|---|---|---|---|---|
| 41 of 49 flagged (main report) | 2 December 2026 | `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_02DEC2026.pkl` | `output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_02DEC2026.json` | `outputs/20261203T162556Z_SMS_legit_masked_senders_as_is/` |
| 40 of 49 flagged (addendum) | 3 December 2026 | `output_5_direct_inference_bundle_hybrid_claude-opus-4-6_03DEC2026.pkl` | `output_5_direct_inference_bundle_manifest_hybrid_claude-opus-4-6_03DEC2026.json` | `outputs/20261204T074523Z_SMS_legit_masked_senders_as_is/` |

Messages: `SMS_legit_masked_senders_as_is.csv`. File fingerprints (SHA-256) are listed in the [developer report](2026-12-03_false_alarm_test_developers.md#sources).

## Results

| | Messages | Share |
|---|---:|---:|
| Genuine texts tested | 49 | 100% |
| Wrongly flagged as fraud | **41** | **84%** |
| Correctly passed as genuine | 8 | 16% |

**Flagged:** store promotions, order, delivery and pickup notices, feedback requests, parking and transit messages, mobile-carrier offers and account notices, and two of three one-time codes (including an Amazon sign-in code).

**Passed:** a bank's anti-scam notice, an Amex security code, an appointment change, a payment reminder, a course-registration reminder, a carrier service notice, and two other messages with no promotional content.

## Why it happens

1. **The model learned that a link means spam.** In the messages it was trained on, almost every message with a link was spam (958 spam against 14 genuine). Real businesses put a link in nearly every text, so to this model they look like spam.
2. **It was taught to spot spam, not fraud.** Claude is asked to act as a "spam analyst." Honest marketing ("40% off — shop now") reads as spam, so it is flagged even though it is not a scam.
3. **A safety rule flags any website the system has not seen before.** On its own this caused only 4 of the 41 false alarms; the model would have flagged most of those messages anyway. But the first time a website appears, it is added to the block list automatically, so every later text from that business is also flagged. Walmart's order texts, for example, were flagged five times in a row.

## Why false alarms matter for seniors

**A missed scam is the more costly error for any single message.** It can mean lost savings that are rarely recovered, along with fear, shame and lost independence. That is why the detector leans towards caution.

**But false alarms are only cheap while they are rare.** At this rate (8 in 10 genuine texts flagged):

- **Seniors learn to ignore the warnings**, including the one on the real scam. Too many false alarms turn into missed scams.
- **Important messages get distrusted.** Sign-in codes, bank security alerts, delivery notices and appointment reminders can lock people out or make them miss care if they are treated as fraud.
- **Families uninstall the product**, and then every scam is missed.

How costly a false alarm is also depends on what the product does with a flag. A gentle warning costs little; blocking or hiding the message costs much more.

## Recommendations and decisions needed

| # | Recommendation | Decision or action |
|---|---|---|
| 1 | Do not put the current model in front of real users. | Leadership decision |
| 2 | Retrain: add genuine business texts that contain links to the training data, and change what Claude is asked to look for from "spam" to "fraud". | Approve a training cycle |
| 3 | Agree a maximum false-alarm rate on genuine messages that a model must meet before release. | Team proposes a number; leadership agrees it |
| 4 | Build a proper test set of several hundred genuine texts **and** known scams, so false alarms and missed scams are both measured. | Approve the effort |
| 5 | Decide what a flag does in the product (a warning label, or blocking the message). | Product decision |
| 6 | Review the rule that blocks a website automatically after its first appearance before any live use. | Team to propose |

## Caveats

- **Small test:** 49 messages, one run per model version. Claude's answers vary slightly between runs, so individual results may shift, but the overall pattern is clear and repeated with both versions.
- **No scams in the set:** the test cannot show how well scams are caught.
- **Masked messages:** personal details were replaced with placeholders, which may affect a few results. Real traffic will not have these placeholders.
- **Cost:** the test made one Claude call per message (49 calls in total). Nothing failed and nothing needed a retry.

## Addendum (4 December 2026): newer model version

We repeated the test on the same 49 genuine texts with the model version trained on 3 December.

| | 2 December version | 3 December version |
|---|---:|---:|
| Wrongly flagged as fraud | 41 (84%) | **40 (82%)** |
| Correctly passed as genuine | 8 | 9 |
| Genuine texts the model was 90% or more sure were fraud | 22 | **27** |

- **The result is practically the same.** Claude read every message the same way in both tests, so the difference comes from the model version alone.
- **It swapped which genuine texts it flags.** It stopped flagging two mobile-carrier offers and started flagging an employee-roster message.
- **It is more confident in its wrong answers.** More genuine texts got a fraud probability of 90% or more.
- **The main cause is unchanged.** A text with a link is still flagged on that alone, so the explanation and recommendations above apply to this version too.
- **What this test cannot show:** whether the newer version catches more scams, because the test contains no scams.

**Recommendation unchanged:** neither version is ready for real users. The retraining in recommendation 2 is still needed.
