# Data-Science-Project-

LaunchPulse AI: Product Launch, Geo-Targeting & Ad Creative Intelligence
LaunchPulse AI is a data science project that helps new founders and independent creators plan a product launch before spending money on it. A founder enters a product category, a one-sentence description, a brand colour, and a target audience age. The app then:
Predicts launch success and ranks the top 3 countries, with a suggested goal ceiling and campaign duration.
Suggests product names (by style and category), scores them, and draws a downloadable logo.
Builds a ready-to-post image, carousel or video ad with AI-written copy, using either an AI-designed layout or the founder's own photo or video.
Gives a posting guide for TikTok, Instagram and YouTube (sizes, lengths, caption, hashtags).


Problem statement
Many new businesses and creators struggle to launch and promote products. They spend on social media ads that get clicks but not buyers, launch in the wrong markets, or set unrealistic funding goals. They need a data-driven way to:
understand what drives buying and engagement,
find the best markets and ad formats,
predict whether a planned launch will succeed before investing heavily.
Datasets
Dataset
Source
What it contains
Used for
Kickstarter Projects
kaggle.com/datasets/kemical/kickstarter-projects 
About 378,000 crowdfunding projects (2009 to 2018): name, category, country, goal, launch and deadline dates, final state
Launch-success model, country ranking, goal and duration advice, name style score
Social Media Ad Engagement
kaggle.com/datasets/ziya07/social-media-ad-engagement-dataset 
About 100,000 ad records: age, gender, location, device type, ad category, engagement duration, previous interaction score, sentiment score, text features (TF-IDF), clicks, impressions, conversions
Ad purchase analysis and audience benchmarks

The raw CSV files are not stored in this repository because of their size. Download them from the links above

Method 
Notebook 1: cleaning and exploration
Kickstarter: kept only finished projects (successful or failed), built the target target_success, calculated campaign duration, launch month and weekday, removed unrealistic durations (outside 1 to 90 days) and goals (outside $100 to $1,000,000), and created goal_vs_category_median (the goal relative to the category's typical goal).

Ad data: removed missing values and under-18 records, grouped ages into 18-24, 25-34, 35-44 and 45+, and created ctr, buy_conversion_rate and did_buy.

Charts: success rate by country, duration, category and goal size; purchase rate by age group, device and ad category.

Checks: the correlation step removes columns calculated from conversions so the result is not circular.
Notebook 2: modelling
Model 1: launch success (Kickstarter)
Target: project succeeded (1) or failed (0).
Features: only information known before launch: main category, sub-category, country, launch weekday, duration, launch month, log of the goal, and goal relative to the category median. Columns such as pledged and backers are known only after launch and are deliberately excluded to avoid data leakage.
Pipeline: scikit-learn Pipeline with one-hot encoding and scaling for logistic regression, and ordinal encoding for tree models, so the app can pass raw values.
Models compared: a baseline that guesses the class share, Logistic Regression, Random Forest, and XGBoost tuned with RandomizedSearchCV (3-fold CV, ROC-AUC).
Split: 80% train (260,262 rows) and 20% test (65,066 rows), stratified.
Explainability: SHAP feature importance.
Model 2: ad purchase (ad dataset)
Target: did_buy (at least one conversion).
Two feature sets: a planning set (age, gender, location, device, ad category), which a founder knows before launching, and a diagnostic set that adds engagement duration, previous interaction score, sentiment and text features, which are only known after the ad runs.
Statistical tests: chi-square tests for ad category, age group and device.
Recommendation engine (launch_utils.py): simulates the model for every country, goal and duration, ranks the top 3 countries, and finds the highest goal that still reaches at least 50% estimated success.
Name style score (name_utils.py): an XGBoost model on simple title features (length, word count, digits, punctuation, category), converted to a 0 to 100 score relative to past Kickstarter titles in the same category.
Results
Model 1: launch success
Model
Accuracy
Precision
Recall
F1
ROC-AUC
PR-AUC
XGBoost (tuned)
0.6856
0.6376
0.5083
0.5656
0.7408
0.6434
Random Forest
0.6756
0.6390
0.4473
0.5262
0.7247
0.6254
Logistic Regression
0.6737
0.6222
0.4838
0.5443
0.7206
0.6176
Baseline (class share)
0.5972
0.0000
0.0000
0.0000
0.5000
0.4028

Interpretation
XGBoost is the best model (ROC-AUC 0.74, versus 0.50 for guessing) and beats the baseline accuracy by about 9 percentage points. It has real signal but is far from perfect: launch success is hard to predict from pre-launch facts alone.
SHAP: the strongest drivers are goal size (log_goal), sub-category, campaign duration and main category. Country, launch month and launch weekday matter much less.
Example output (Technology, $8,500 goal, 30 days): France 47.6%, United States 46.0%, United Kingdom 43.9% estimated success. The gaps between countries are only a few points, so the country ranking should be read as a hint, not a guarantee. For the best country in that example, the engine suggested a goal ceiling of about $1,870 over 20 days (about 61% estimated success).

Model 2: ad purchase
About 89.8% of ad records contain a purchase, so the classes are very imbalanced. A model that always predicts "bought" scores 0.898 accuracy, so accuracy is not meaningful here.
ROC-AUC of the planning model: 0.51. ROC-AUC of the diagnostic model: 0.50. Both are no better than random guessing.
Chi-square tests: ad category (p = 0.558), age group (p = 0.677), and device type (p = 0.235) are all not statistically significant.
Four alternative targets (purchase, high CTR, high conversions, high purchase efficiency) were also tested and gave ROC-AUC of about 0.50.
Interpretation: In this dataset, audience, device, and ad category show no measurable link to purchases. This is a legitimate finding, not a bug. The SHAP chart for the ad model only shows what a model learned from noise, so it is not used to claim "what drives purchases". In addition, ad_category contains the codes 0 to 4, not named formats (video, carousel, image), so this dataset cannot identify a winning ad format.
Name style score
The name score is a small, optional feature. Kickstarter titles are mostly long and descriptive, while brand names are short, so the score compares a name's style with past titles and is not a judgment of the name's quality or a prediction of success. The app labels it a weak signal.
Business recommendations
Set a realistic funding goal first. Goal size is the strongest driver of launch success. Use the Launch Predictor to find the highest goal that still keeps the estimated success chance at or above 50%, instead of picking a number by feel.
Choose your niche carefully. Sub-category and category matter far more than the launch country, so spend research time on positioning in the right niche.
Test campaign duration. Duration is a top-3 driver. Compare durations in the app for your own category instead of defaulting to the longest option.
Do not over-invest in country choice. The estimated differences between the top countries are small (a few percentage points). Pick a market where you can actually reach customers, and use the ranking as a tie-breaker.
Do not trust claims about a "best" ad format without testing. Our ad data showed no significant difference between audiences, devices or ad categories. Run small A/B tests with your own budget and measure purchases, not just clicks.
Ad creative advice in the app is general platform best practice, such as a hook in the first seconds, vertical video for TikTok and Reels, and a clear call to action. It is not derived from our datasets.
The web app
The Streamlit app collects all inputs on the page (category, one-sentence description, brand colour, target age and an optional photo or video) and offers four tabs:
Tab
What it does
Launch Predictor
Top 3 countries, suggested goal ceiling and duration, a success chart by goal and duration, and a "test my own plan" box
Brand Studio
Name suggestions by style (Modern, Playful, Luxury, Techy) and by category, a "generate new names" button that never repeats names, a field for the founder's own name, a name style score, and a downloadable PNG logo
Ad Studio
Image, carousel (ZIP of PNGs) and video (MP4) ads sized for the chosen platform. The writing style and pacing change with the target age, and the hook comes first. Source can be an AI-designed ad or the founder's own photo or video
Posting Guide
Recommended platforms, size and length rules for TikTok, Instagram and YouTube, caption and hashtags, a short video script, and a link to the platform's upload page

AI text (names, ad copy, captions, hashtags, scripts) comes from the Google Gemini API (free tier). Without an API key the app still works with template names and copy.
No tool can guarantee that an ad appears after a certain number of scrolls. That depends on each platform's algorithm and the advertiser's budget, so the app provides a posting guide instead of promising reach.

Limitations
Kickstarter measures crowdfunding success, not product sales. It is a proxy for whether people will back a new product, and the data ends in 2018.
Estimates are not guarantees. The launch model has a ROC-AUC of 0.74, and its percentages are estimates from historical patterns. Correlation is not causation.
Country differences are small, so the ranking is a weak signal.
The ad dataset showed no usable signal (ROC-AUC about 0.50, no significant chi-square tests), and it has no real ad-format column. Ad format advice is therefore general best practice, not a data finding.
The two datasets are unrelated and were modelled separately. They are not merged into one model.
"AI ad" means AI-written copy on an automatically designed layout or on the user's own media. It is not fully AI-generated footage.
The name style score is weak and is not a measure of name quality.

Tools and libraries
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, SHAP, SciPy, joblib, Pillow, MoviePy, Streamlit, Google Gemini API (google-genai), Jupyter.


Tools and libraries
Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, SHAP, SciPy, joblib, Pillow, MoviePy, Streamlit, Google Gemini API (google-genai), Jupyter.
