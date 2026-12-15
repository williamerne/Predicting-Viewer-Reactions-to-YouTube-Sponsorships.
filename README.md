# Predicting Viewer Reactions to YouTube Sponsorships

**Team:** William Erne, Samuel Bianco, Cameron Haller, Avery Scott · Miami University MSBA
(ISA 514: Managing Big Data)
**Tools:** Python, YouTube Data API v3, SponsorBlock API, MongoDB, RoBERTa & VADER
sentiment, scikit-learn

## Business Question
Sponsorships pay for much of YouTube, but viewers often push back on ads. Can we predict,
from how a sponsorship is done (brand, placement, length, discount code, and channel
size), whether a video's sponsor-related comments will be unusually negative?

## Data
- **YouTube Data API:** 156 creators, 4,509 videos, and 1.9M comments, plus channel,
  video, and comment metadata
- **SponsorBlock API:** 2,337 crowdsourced sponsor segments giving the exact start and
  end times of each ad read
- **Video descriptions:** parsed with regex to identify the sponsoring brand, its
  category (VPN, finance, food/health, etc.), and whether a discount code was offered
- All sources joined in MongoDB on `video_id`

## Approach
1. **Sentiment scoring:** scored every comment with VADER and RoBERTa. We chose RoBERTa
   because it caught "skip the ad" complaints that VADER scored as neutral or positive.
2. **Sponsor comment tagging:** flagged 22,344 comments as sponsor-related by keyword or
   by a timestamp inside the ad segment
3. **Target:** labeled each video as a high or low negative reaction (median split on
   the share of negative sponsor comments)
4. **Features:** 49 features across sponsorship timing, brand and offer, channel and
   video traits, and engagement
5. **Modeling:** random forest and gradient boosting, tuned with grid search and
   cross-validation. Train and test were **split by creator**, so the test set (307
   videos, 25 channels) contains only channels the model never saw.

## Key Findings
- **Random forest performed best:** 0.65 balanced accuracy and 0.70 AUC on unseen
  creators, vs. 0.50 for a no-skill baseline
- **Preventing leakage mattered:** a random split scored 0.74, but only because 95 of
  99 test channels also appeared in training. Splitting by creator gives an honest
  estimate.
- **Audience matters more than the ad:** channel and genre traits drove most
  predictions. Sponsorship features accounted for about a third of importance.
- **Brand category:** finance, privacy/security, and food/health sponsors drew the
  most negative reactions
- **Placement:** end-of-video reads did slightly better (45% negative vs. 52% for
  full-video sponsorships). Ad length showed no clear effect.

## Recommendations for Creators
Know your audience first. Be selective with finance and privacy/security sponsors, and
consider end-of-video placement. Don't assume shorter ads alone will prevent backlash.

## Limitations
SponsorBlock data is crowdsourced and incomplete. View and like counts are current
totals, not counts at publication. Commenters don't represent all viewers. And
predicting reactions for new creators remains hard, which suggests factors outside
this data drive much of the response.

## Files
- `youtube_sponsorship_pipeline.ipynb`: data collection, MongoDB joins, sentiment scoring
- `Cleaning_and_Modeling_combined.ipynb`: brand parsing, feature engineering, modeling, evaluation
- `Executive Summary.docx`: one-page summary of findings
- `514 Final Project - YouTube Sponsorship.pdf`: presentation slides
