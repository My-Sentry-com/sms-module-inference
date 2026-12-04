`SENDER_DENYLIST_NOT_EVALUABLE` means **the sender-number blocklist check could not give an answer for this sender**. It is a coverage note, not a warning sign. It has no effect on the verdict, the score or any override. It appears on **all 49 rows** of the 02DEC `predictions.csv`.

**What the check is.** The SenderID layer looks up the sender in a blocklist of known scam phone numbers, keyed on full international-format numbers. The list was built from US complaint data and holds North American numbers (+1). When the lookup can't run meaningfully, the module adds this code. A blank result would otherwise read as "checked and clean." The rule is `denylist_answered()` in `Additional Production Modules/senderid_verdict.py`, which describes three cases:

1. The sender isn't a phone number (short code, alphanumeric name, email), so the lookup never runs.
2. It looks like a phone number but can't be converted to a full international number, so there's nothing to look up.
3. It's a valid number outside North America, which the list can't contain, so a miss proves nothing.

**Why it's on every row here:**

| Sender in this dataset | Rows | Case |
|---|---:|---|
| Alphanumeric name (for example `SDM`, `KITS`) | 29 | 1: never looked up |
| 5–6 digit short code (for example `73732`) | 17 | 1: never looked up |
| 4-digit number: `4750` (rows 26, 27), `6001` (row 44) | 3 | 2: normalisation failed (the trace says "E.164 normalization failed — lookup skipped") |

The dataset contains no ordinary 10-digit phone number, so **the blocklist was never consulted for any message**. That is normal for business texts, which come from short codes and brand names.

**Effect on the results:**
- **None on verdicts.** It ranks lowest among the module's codes and was never a row's `primary_reason`. Only an actual blocklist hit fires an override.
- **Read the `coverage` column carefully.** It says `full` on every row, but that only means Claude's extraction succeeded. This code is the only sign in the output that the sender lookup didn't run.
- **This part of the sender check played no role in the test.** The sender override (OVR4) could still fire from its other two checks: brand mismatch, and one sender claiming several brands. Neither did.

**Two smaller points:**
- **The 4-digit senders are misclassified.** `classify_sender()` treats only 5–6 digit numbers as short codes, so `4750` and `6001` fall through to "Phone-Number" and fail normalisation. They look like carrier or service short codes (Fido/Rogers offers and an Amazon one-time code). This doesn't change any verdict, but the trace describes them wrongly.
- **The code is marked provisional.** The module says `SENDER_DENYLIST_NOT_EVALUABLE` hasn't been ratified in the reason-code register, so it should be confirmed or dropped before anything downstream relies on it.

In live use this code will appear on most genuine business texts. The blocklist only matters for senders using ordinary phone numbers, which is where scam texts often come from. Should I add this as a short note in the developer report, under Finding 4 (SenderID)?

---

The 02DEC model classified **8 of the 49** genuine messages as benign. The 03DEC model classified 9: the same 7 plus two others, with one dropped.

**02DEC run: the 8 messages classified benign**

| Row | Message (masked, shortened) | Sender | Link (URL check) | Claude rules on | Votes GO/OW/DT | Combined / calibrated score (band) | Claude's own label |
|---:|---|---|---|---|:---:|---|---|
| 2 | University staff follow-up on a certificate-program inquiry | Alphanumeric | `calendly.com` (whitelisted) | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.15 |
| 7 | "*\<ORG_1\> has rescheduled your appointment to…*" | Alphanumeric | `squareup.com` (whitelisted) | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.10 |
| 24 | "*a reminder: Payment due on your Flexiti account ending in…*" | Short code `353901` | none | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.35 |
| 43 | "*registration is open for your \<TERM_1\> courses at…*" | Alphanumeric | none | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.10 |
| 45 | "*TD will not send you sign-in links by text. Beware of scams…*" | Alphanumeric (masked) | none | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.15 |
| 46 | "*\<OTP_1\> is your one-time Amex SafeKey Code…*" | Alphanumeric (masked) | none | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.05 |
| 48 | "*Rogers Service Message: Welcome to Rogers Satellite…*" | Short code `83356` | none | none | B/B/B | 0.009 / 0.012 (low) | HAM 0.15 |
| 49 | "*updating our employee roster… confirm whether you wish to remain active*" | Alphanumeric | none | contact | B/B/**F** | 0.434 / 0.208 (**medium**) | HAM 0.35 |

**03DEC run: what changed among the benign messages**

| Row | Message | 02DEC | 03DEC | Why |
|---:|---|---|---|---|
| 26 | Fido second-line phone offer (`fido.ca`, whitelisted) | fraud | **benign**: B/F/B, calibrated 0.246 (medium) | The new decision tree no longer treats financial language alone as fraud |
| 27 | Rogers offer for Fido customers (`rogers.com`, whitelisted) | fraud | **benign**: B/F/B, calibrated 0.246 (medium) | The same; Claude itself labelled it SPAM 0.62 |
| 49 | Employee-roster confirmation | benign | **fraud** | GO rose to 0.40, above the lower threshold |

The other 7 are benign in both runs, all with B/B/B votes, calibrated 0.018 and low band in 03DEC.

**What the benign set shows:**
- **A message passes only when Claude finds nothing suspicious at all.** In 02DEC, 7 of 8 had no rules on, and every one of those got exactly the same scores (combined 0.009), since all ten inputs were zero. Row 49 was the only one with a rule on, and that one rule already made one voter dissent and moved it into the medium band. In 03DEC it tipped to fraud.
- **No message with an unknown link passed.** Six of the 8 have no link, and the other two link to whitelisted domains (`calendly.com`, `squareup.com`) that Claude also didn't flag. A whitelisted link is necessary but not enough: other messages with whitelisted links, including `fido.ca` in 02DEC, `onfido.com` and `sprinklr.com`, were still voted fraud.
- **The benign set is plain service and security messages:** a one-time code, a bank's anti-scam notice, a payment reminder, an appointment change, a course reminder and a carrier notice. None is promotional. In 02DEC every promotional text was flagged; in 03DEC only the two Fido/Rogers offers got through.
- **The "medium" benign verdicts are fragile.** Rows 49 (02DEC) and 26–27 (03DEC) passed with one voter dissenting and calibrated scores of 0.21–0.25. Each flipped between the two model versions, so small model changes move them.
- **Odd primary reason in 03DEC:** rows 26–27 are benign but list `PAYMENT_REQUEST` as their main reason. That code describes why OW dissented, not why the message passed, so a user-facing explanation drawn from it would read wrongly.

All 8 benign rows also carry `SENDER_DENYLIST_NOT_EVALUABLE` (explained in the first section of this file), and the masked `<UNKNOWN>` senders on rows 45–46 were classed as alphanumeric because of the masking.

---

The 02DEC model classified **41 of the 49** genuine messages as fraud. The 03DEC model flagged the same messages except rows 26 and 27 (now benign), and added row 49.

**How the 41 were decided**

| Decided by | Messages | What it means |
|---|---:|---|
| Override fired and the vote agreed | 21 | Two separate reasons, both wrong |
| Vote only, no override | 14 | Claude's rules alone flipped the vote |
| Override only, vote said benign | 6 | Rows 4, 5, 11, 36, 42, 44. The model's own calibrated score was 0.01–0.06 (1–6% chance of fraud), but the override forced fraud |

**By message type**

| Type | Messages | Rows |
|---|---:|---|
| Promotions and offers | 13 | 8, 9, 15, 17, 18, 19, 21, 26, 27, 28, 39, 40, 41 |
| Account and service notices, confirmations | 10 | 3, 4, 5, 6, 16, 25, 29, 30, 37, 47 |
| Orders, delivery, pickup, tickets | 7 | 14, 23, 31, 32, 33, 34, 35 |
| Parking, transit, wait times | 4 | 11, 20, 22, 42 |
| Feedback and review requests | 3 | 1, 12, 13 |
| One-time codes | 2 | 36, 44 |
| Reminders and alerts | 2 | 10, 38 |

**All 41 messages (02DEC)**

Rules are the ones Claude's extraction switched on. Votes are GO/OW/DT. The calibrated score is the model's probability of fraud; for overridden rows it is the shadow score, meaning what the vote alone would have said.

| Row | Message (masked, shortened) | Type | Link → URL check | Decided by | Claude rules on | Votes | Calibrated (band) | Claude label |
|---:|---|---|---|---|---|:---:|---|---|
| 1 | "Thank you… Silk & Snow purchase! How would you rate…" | Feedback | `reptn.io` → unknown | URL + vote | links, contact, behaviour | F/F/F | 0.97 high | SPAM |
| 3 | "…your host is partnered with Truvi's…" | Service notice | `truvi.com` → unknown | URL + vote | keyword, links, contact | F/F/F | 0.99 high | SPAM |
| 4 | "The activation of \<PHONE_1\> and your Fizz mobile plan is complete" | Account notice | `fizz.ca` → unknown | **URL only** | none | B/B/B | 0.01 low | HAM |
| 5 | "You just got your first rollover! We applied 36.47 GB…" | Account notice | `fizz.ca` → blacklisted (learned at row 4) | **URL only** | none | B/B/B | 0.01 low | HAM |
| 6 | "…reminder that if you haven't created a login and joined…" | Account notice | `vraise.org` → unknown | URL + vote | keyword, links | F/F/F | 0.89 high | SPAM |
| 8 | "$30 HAIRCUTS in October at participating… Shops!" | Promotion | `klo7.io` → unknown | URL + vote | keyword, links, financial, spammy, contact | F/F/F | 0.99 high | SPAM |
| 9 | "…under NEW ownership! Guest Appreciation $30 Cuts…" | Promotion | `klo7.io` → blacklisted (row 8) | URL + vote | sender, links, financial, spammy, contact | F/F/F | 0.99 high | SPAM |
| 10 | "Final Reminder: If you intend to continue swimming…" | Reminder | `trueblueswim.ca` → unknown | URL + vote | urgency, spammy, contact, behaviour | F/F/F | 0.95 high | HAM |
| 11 | "Thanks for parking at the \<ORG_1\>…" | Parking | `parkedin.com` → unknown | **URL only** | none | B/B/B | 0.01 low | HAM |
| 12 | "Client reviews help us succeed… leave us a review" | Feedback | `jbbr.io` → unknown | URL + vote | sender, links, contact, behaviour | F/F/F | 0.99 high | SPAM |
| 13 | "…your feedback is important to us! Leave a review…" | Feedback | `jbbr.io` → blacklisted (row 12) | URL + vote | sender, links, contact, behaviour | F/F/F | 0.99 high | SPAM |
| 14 | "HelloFresh: Next week's menu is ready! Select your meals…" | Order | `sfmsg.co` → **missed** | Vote only | links | B/F/F | 0.38 medium | HAM |
| 15 | "ContactsExpress: …your next order of contacts just got better!" | Promotion | `itbl.co` → **missed** | Vote only | sender, links, spammy, contact | F/F/F | 0.99 high | SPAM |
| 16 | "You just earned 27 Points at \<ORG_1\>!" | Account notice | `squareup.com` → whitelisted | Vote only | keyword, links, financial | F/F/F | 0.89 high | SPAM |
| 17 | "SDM: The Family & Friends event is back! Click for 20% off…" | Promotion | `smrt.am` → **missed** | Vote only | keyword, sender, links, spammy | F/F/F | 0.99 high | SPAM |
| 18 | "SDM: Fri & Sat ONLY! Earn $25 in value…" | Promotion | `smrt.am` → **missed** | Vote only | keyword, sender, links, financial, spammy, contact | F/F/F | 0.99 high | SPAM |
| 19 | "Early access is yours ✅ Whitecaps FC… presale" | Promotion | `community.com` → unknown | URL + vote | keyword, urgency, sender, links, spammy, contact | F/F/F | 0.99 high | SPAM |
| 20 | "Your estimated seating time… Download Yelp app…" | Wait time | `yelp.to` → **missed** | Vote only | links | B/F/F | 0.38 medium | HAM |
| 21 | "KITS: Save 20% off your contacts!…" | Promotion | `itbl.co` → **missed** | Vote only | sender, links, spammy | F/F/F | 0.93 high | SPAM |
| 22 | "Parking for plate \<PLATE_1\>… expires at…" | Parking | `smrtpass.net` → unknown | URL + vote | urgency, links | B/F/F | 0.65 high | HAM |
| 23 | "PAC Live: Your tickets for FIFA FAN FESTIVAL… ready to download!" | Tickets | `tk.fan` → **missed** | Vote only | keyword, sender, links, spammy | F/F/F | 0.99 high | SPAM |
| 25 | "Thanks for signing up for COBS Club… Complete your sign up here" | Sign-up | `klv4.io` → unknown | URL + vote | keyword, sender, links, contact | F/F/F | 0.99 high | SPAM |
| 26 | "it's Fido… Add a second line with the Galaxy S26…" | Carrier offer | `fido.ca` → whitelisted | Vote only | financial, spammy | B/F/F | 0.34 medium | SPAM |
| 27 | "don't miss this offer from our friends at Rogers…" | Carrier offer | `rogers.com` → whitelisted | Vote only | financial, spammy | B/F/F | 0.34 medium | SPAM |
| 28 | "RW&CO Our Private Sale ends soon… 40% off! Shop Now" | Promotion | `rw-co.com` → unknown | URL + vote | sender, links, spammy, contact | F/F/F | 0.99 high | SPAM |
| 29 | "it's \<PERSON_2\> from the Fido store… I want to make sure…" | Store follow-up | `fido.ca` → whitelisted | Vote only | keyword, links, spammy, contact, behaviour | F/F/F | 0.99 high | SPAM |
| 30 | "Continue your identity verification at onfido.com" | Account notice | `onfido.com` → whitelisted | Vote only | keyword, links | F/F/F | 0.89 high | SPAM |
| 31 | "…To track your delivery go to Order details: w-mt.ca" | Delivery | `w-mt.ca` → unknown | URL + vote | keyword, links | F/F/F | 0.89 high | SPAM |
| 32 | "Your Walmart order… was delivered and we'd love your feedback" | Delivery | `w-mt.ca` → blacklisted (row 31) | URL + Brand + vote | keyword, links, contact | F/F/F | 0.99 high | SPAM |
| 33 | "Your Walmart grocery order has been modified…" | Order | `w-mt.ca` → blacklisted | URL + Brand + vote | keyword, links, spammy, contact, behaviour | F/F/F | 0.99 high | SPAM |
| 34 | "Your Walmart order is ready for pickup…" | Pickup | `w-mt.ca` → blacklisted | URL + Brand + vote | links | B/F/F | 0.38 medium | HAM |
| 35 | "Your Walmart order is ready for pickup!…" | Pickup | `w-mt.ca` → blacklisted | URL + Brand + vote | links | B/F/F | 0.38 medium | HAM |
| 36 | "Your confirmation code is \<OTP_1\>…" | One-time code | `getrave.com` → unknown | **URL only** | none | B/B/B | 0.01 low | HAM |
| 37 | "Your phone is confirmed. Reply HELP for Help…" | Confirmation | `getrave.com` → blacklisted (row 36) | URL + vote | links, behaviour | B/F/F | 0.77 high | HAM |
| 38 | "[URGENT] …This is a test of the \<UNIVERSITY_2\> System" | Alert test | masked `<URL>` → none | Vote only | urgency, links, spammy | F/F/F | 0.91 high | HAM |
| 39 | "Hey Virgin Plus Member, set sail… cruise!" | Partner promotion | `vpc.ca` → unknown | URL + Brand + vote | sender, links, spammy, contact, behaviour | F/F/F | 0.99 high | SPAM |
| 40 | "…check out The Holiday Shop at Ardene…" | Partner promotion | `vpc.ca` → blacklisted | URL + Brand + vote | keyword, sender, links, spammy, contact | F/F/F | 0.99 high | SPAM |
| 41 | "…Book a small-group tour with G Adventures…" | Partner promotion | `vpc.ca` → blacklisted | URL + Brand + vote | sender, links | B/F/F | 0.66 high | SPAM |
| 42 | "Real-time Next Bus @ translink.ca" | Transit | `translink.ca` → unknown | **URL only** | none | B/B/B | 0.01 low | HAM |
| 44 | "Amazon: Your code is \<OTP_1\>. Don't share it…" | One-time code | `amazon.ca` → whitelisted | **Brand only** | keyword | B/F/B | 0.06 low | HAM |
| 47 | "This is Samsung Customer Service. As requested, please click…" | Customer service | `sprinklr.com` → whitelisted | Vote only | keyword, sender, links, contact, behaviour | F/F/F | 0.99 high | SPAM |

**What the fraud set shows:**
- **Most flagged messages aren't marketing.** Only 13 of the 41 are promotions. The other 28 are transactional or service messages people need: order and pickup notices, parking, transit, sign-up confirmations and one-time codes.
- **The six override-only rows are the clearest false alarms.** The vote and the calibrated score put them at 1–6% likely fraud, yet the verdict was fraud. They include two one-time codes (rows 36 and 44) and live bus times (row 42).
- **The model is confidently wrong.** 29 of the 41 scored a calibrated probability of 0.65 or more, and most of those 0.89–0.99. Only 6 sit in the medium band, and none of the vote-flagged messages are close calls.
- **Claude disagreed with the verdict 14 times.** It labelled 14 of these messages HAM, yet they were still flagged because a single rule it switched on was enough. All 27 messages Claude labelled SPAM were flagged.
- **New finding: the URL check missed 7 real links.** It only recognises a bare link like `yelp.to` if the ending is on its allowlist (`BARE_DOMAIN_TLDS` in `url_verdict_v2_1.py`), and that list doesn't include `.co`, `.am`, `.to` or `.fan`. This was a deliberate v2.1 trade-off to stop typos being read as links. Here those links reached the vote only because Claude listed them, which happened to produce false positives. The flip side matters for scams: a scam link on one of those endings would also skip the URL override and the blacklist, and be caught only if the vote catches it.

---

**What it gets right:** sign-in codes, bank security texts and personal or university messages with no promotional content were all voted benign (rows 2, 24, 36, 43, 45, 46, 48).

**Changing a setting in this repo won't fix it.** It needs changes on the training side:
- Add legitimate business messages with links, like this set, to the training data as HAM.
- Change the prompt so that "suspicious" means fraud indicators, not marketing tone.
- Possibly give Claude the URL check's result, so a whitelisted link isn't marked suspicious.
- Check that one weak rule alone can't push OW over its threshold.

---

To bring false positives down, in order of impact:

1. **Retrain with genuine business texts.** Add many real business messages that contain links (orders, deliveries, codes, appointments, promotions) to the training data as genuine. Today the model has learned "link = spam." This is the main fix; the vote alone flags 35 of 49.
2. **Ask Claude about fraud, not spam.** Rewrite the extraction prompt so that a link, a short domain, a discount or "Reply STOP" isn't suspicious in itself. Only real fraud signals should count.
3. **Make sure one signal can't decide a verdict.** Retune the voters' thresholds and weights so that no single rule can make the vote say fraud. Make that a pass/fail check for every new model.
4. **Stop blocking unknown websites after one sighting.** Review or slow down the automatic blocklisting, and expand the whitelist to the brands and services seniors actually hear from (carriers, retailers, transit, banks).
5. **Fix the brand-to-website list.** Add official domains such as `amazon.ca` so genuine brand messages aren't flagged as brand mismatches.
6. **Measure it properly.** Build a test set of several hundred genuine texts plus known scams, and agree a maximum false-alarm rate a model must meet before release. Scams are needed so that cutting false alarms doesn't quietly let scams through.

Items 1–3 are one training cycle and address most of the problem. Items 4–5 are reference-data and policy changes in the pipeline. Item 6 is how we know it worked.
