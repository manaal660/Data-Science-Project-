import numpy as np
import pandas as pd

COUNTRY_NAMES = {
    'US': 'United States', 'GB': 'United Kingdom', 'CA': 'Canada', 'AU': 'Australia',
    'DE': 'Germany', 'FR': 'France', 'IT': 'Italy', 'ES': 'Spain', 'NL': 'Netherlands',
    'SE': 'Sweden', 'DK': 'Denmark', 'NO': 'Norway', 'IE': 'Ireland', 'CH': 'Switzerland',
    'AT': 'Austria', 'BE': 'Belgium', 'NZ': 'New Zealand', 'HK': 'Hong Kong',
    'SG': 'Singapore', 'MX': 'Mexico', 'JP': 'Japan', 'LU': 'Luxembourg',
}

LAUNCH_CAT_COLS = ['main_category', 'category', 'country', 'launch_day']
LAUNCH_NUM_COLS = ['duration_days', 'launch_month', 'log_goal', 'goal_vs_category_median']
LAUNCH_FEATURES = LAUNCH_CAT_COLS + LAUNCH_NUM_COLS


def make_launch_features(df, category_median_map):
    """Turn raw launch inputs into the exact features the model expects."""
    out = df.copy()
    out['log_goal'] = np.log1p(out['usd_goal_real'])
    med = out['main_category'].map(category_median_map)
    out['goal_vs_category_median'] = (out['usd_goal_real'] / med).fillna(1.0)
    return out[LAUNCH_FEATURES]


def simulate(model, category_median_map, main_category, category, countries, goals,
             durations, launch_month=3, launch_day='Tuesday'):
    """Predict success probability for every country x goal x duration combination."""
    rows = [dict(main_category=main_category, category=category, country=c,
                 usd_goal_real=float(g), duration_days=int(d),
                 launch_month=launch_month, launch_day=launch_day)
            for c in countries for g in goals for d in durations]
    scen = pd.DataFrame(rows)
    X = make_launch_features(scen, category_median_map)
    scen['success_prob'] = model.predict_proba(X)[:, 1]
    return scen


def rank_countries(model, category_median_map, main_category, category, goal_usd,
                   duration_days, countries, top_n=3, launch_month=3, launch_day='Tuesday'):
    res = simulate(model, category_median_map, main_category, category, countries,
                   [goal_usd], [duration_days], launch_month, launch_day)
    res['country_name'] = res['country'].map(COUNTRY_NAMES).fillna(res['country'])
    return (res.sort_values('success_prob', ascending=False)
               .head(top_n)[['country', 'country_name', 'success_prob']]
               .reset_index(drop=True))


def goal_grid(goal_series):
    """Realistic goal values for a category (10th to 90th percentile)."""
    pct = np.percentile(goal_series, [10, 20, 30, 40, 50, 60, 70, 80, 90])
    return sorted(set(float(x) for x in np.round(pct, -1)))


def recommend_goal_and_duration(model, category_median_map, main_category, category,
                                country, goals, durations=(15, 20, 30, 45, 60),
                                min_prob=0.5, launch_month=3, launch_day='Tuesday'):
    """Highest goal that still reaches min_prob success, with its best duration."""
    res = simulate(model, category_median_map, main_category, category, [country],
                   goals, durations, launch_month, launch_day)
    ok = res[res['success_prob'] >= min_prob]
    if len(ok):
        best = ok.sort_values(['usd_goal_real', 'success_prob'], ascending=[False, False]).iloc[0]
        met = True
    else:
        best = res.sort_values('success_prob', ascending=False).iloc[0]
        met = False
    return {'goal': best['usd_goal_real'], 'duration': int(best['duration_days']),
            'success_prob': float(best['success_prob']), 'meets_target': met, 'table': res}


def age_to_group(age):
    if age <= 24: return '18-24'
    if age <= 34: return '25-34'
    if age <= 44: return '35-44'
    return '45+'
