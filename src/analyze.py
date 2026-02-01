#!/usr/bin/env python3
"""
Statistical analysis and visualization of extracted features.

Messy Data Handling:
1. Missing values (NaN): Drop or impute depending on extent
2. Outliers: Use robust statistics (median, IQR) alongside mean
3. Small sample size: Use non-parametric tests (Mann-Whitney U)
4. Imbalanced groups: Report separately, don't aggregate
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set style for professional plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

def load_features(csv_path="results/features.csv"):
    """Load extracted features with validation."""
    if not Path(csv_path).exists():
        print(f"❌ ERROR: {csv_path} not found")
        print("Run src/extract.py first to extract features")
        sys.exit(1)
    
    df = pd.read_csv(csv_path)
    print(f"\n📊 Loaded {len(df)} streams from {csv_path}")
    return df

def handle_missing_data(df):
    """
    Handle missing values with transparency.
    
    Messy Data Strategy:
    - Report missing data counts
    - For comparison: only use complete cases
    - For visualization: show missing as separate category
    """
    print("\n🔍 Missing Data Analysis")
    print("-" * 60)
    
    missing_summary = df.isnull().sum()
    feature_cols = ['energy_variance', 'silence_ratio', 'motion_intensity', 
                    'speaking_rate', 'hook_ratio']
    
    for col in feature_cols:
        missing_count = missing_summary[col]
        if missing_count > 0:
            print(f"  ⚠️  {col}: {missing_count}/{len(df)} missing ({missing_count/len(df)*100:.1f}%)")
        else:
            print(f"  ✓ {col}: Complete")
    
    # Create clean dataset for statistical tests
    df_clean = df.dropna(subset=feature_cols)
    
    if len(df_clean) < len(df):
        print(f"\n  Using {len(df_clean)}/{len(df)} complete cases for statistical analysis")
    
    return df_clean

def compare_groups(df):
    """
    Statistical comparison between High and Low performing streams.
    
    Messy Data Handling:
    - Small sample: Use Mann-Whitney U (non-parametric)
    - Outliers: Report median + IQR alongside mean
    - Effect size: Calculate Cohen's d for practical significance
    """
    print("\n📈 Statistical Comparison: High vs Low Performance")
    print("=" * 80)
    
    feature_cols = ['energy_variance', 'silence_ratio', 'motion_intensity', 
                    'speaking_rate', 'hook_ratio']
    
    results = []
    
    for feature in feature_cols:
        high_vals = df[df['category'] == 'High'][feature].dropna()
        low_vals = df[df['category'] == 'Low'][feature].dropna()
        
        if len(high_vals) == 0 or len(low_vals) == 0:
            print(f"\n⚠️  {feature}: Insufficient data for comparison")
            continue
        
        print(f"\n{feature.upper().replace('_', ' ')}")
        print("-" * 80)
        
        # Descriptive statistics (robust to outliers)
        high_mean = np.mean(high_vals)
        high_median = np.median(high_vals)
        high_std = np.std(high_vals)
        
        low_mean = np.mean(low_vals)
        low_median = np.median(low_vals)
        low_std = np.std(low_vals)
        
        print(f"  High Performing: Mean={high_mean:.4f}, Median={high_median:.4f}, SD={high_std:.4f}")
        print(f"  Low Performing:  Mean={low_mean:.4f}, Median={low_median:.4f}, SD={low_std:.4f}")
        
        # Statistical test (Mann-Whitney U for small samples)
        statistic, p_value = stats.mannwhitneyu(high_vals, low_vals, alternative='two-sided')
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((high_std**2 + low_std**2) / 2)
        cohens_d = (high_mean - low_mean) / (pooled_std + 1e-10)
        
        print(f"  Mann-Whitney U: U={statistic:.2f}, p={p_value:.4f}", end="")
        if p_value < 0.05:
            print(" *** SIGNIFICANT")
        else:
            print()
        
        print(f"  Effect Size (Cohen's d): {cohens_d:.2f}", end="")
        if abs(cohens_d) > 0.8:
            print(" (Large)")
        elif abs(cohens_d) > 0.5:
            print(" (Medium)")
        elif abs(cohens_d) > 0.2:
            print(" (Small)")
        else:
            print()
        
        results.append({
            'feature': feature,
            'high_mean': high_mean,
            'low_mean': low_mean,
            'p_value': p_value,
            'cohens_d': cohens_d
        })
    
    return pd.DataFrame(results)

def create_visualizations(df, stats_df):
    """
    Generate comparison visualizations.
    
    Handles missing data by showing actual sample sizes in plots.
    """
    print("\n📊 Generating Visualizations")
    print("-" * 60)
    
    feature_cols = ['energy_variance', 'silence_ratio', 'motion_intensity', 
                    'speaking_rate', 'hook_ratio']
    
    # Figure 1: Box plots comparison
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    for idx, feature in enumerate(feature_cols):
        ax = axes[idx]
        
        # Prepare data
        plot_data = df[['category', feature]].dropna()
        
        # Box plot
        sns.boxplot(data=plot_data, x='category', y=feature, ax=ax, 
                   palette={'High': '#2ecc71', 'Low': '#e74c3c'})
        
        # Add individual points
        sns.stripplot(data=plot_data, x='category', y=feature, ax=ax,
                     color='black', alpha=0.4, size=8)
        
        # Formatting
        ax.set_title(f"{feature.replace('_', ' ').title()}", fontsize=14, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Value', fontsize=11)
        
        # Add sample sizes
        high_n = len(plot_data[plot_data['category'] == 'High'])
        low_n = len(plot_data[plot_data['category'] == 'Low'])
        ax.text(0.02, 0.98, f'n={high_n}', transform=ax.transAxes, 
               va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.text(0.98, 0.98, f'n={low_n}', transform=ax.transAxes, ha='right',
               va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Add significance stars if applicable
        if not stats_df.empty:
            feature_stats = stats_df[stats_df['feature'] == feature]
            if not feature_stats.empty and feature_stats.iloc[0]['p_value'] < 0.05:
                y_max = plot_data[feature].max()
                ax.text(0.5, y_max * 1.05, '***', ha='center', fontsize=20, color='red')
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    plt.suptitle('Signal Comparison: High vs Low Performing IRL Streams', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    output_path = Path("results/comparison_boxplots.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    
    # Figure 2: Effect sizes
    if not stats_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#2ecc71' if d > 0 else '#e74c3c' for d in stats_df['cohens_d']]
        
        ax.barh(stats_df['feature'], stats_df['cohens_d'], color=colors, alpha=0.7, edgecolor='black')
        ax.axvline(0, color='black', linewidth=1, linestyle='--')
        ax.axvline(-0.8, color='gray', linewidth=0.5, linestyle=':', label='Large Effect')
        ax.axvline(0.8, color='gray', linewidth=0.5, linestyle=':')
        
        ax.set_xlabel("Effect Size (Cohen's d)", fontsize=12, fontweight='bold')
        ax.set_ylabel('')
        ax.set_title("Effect Sizes: High vs Low Performers\n(Positive = Higher in High Performers)", 
                    fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        output_path = Path("results/effect_sizes.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {output_path}")
    
    plt.close('all')

def generate_summary_report(df, stats_df):
    """Generate text summary of findings."""
    output_path = Path("results/analysis_summary.txt")
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("STREAM PERFORMANCE ANALYSIS - STATISTICAL SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Total Streams Analyzed: {len(df)}\n")
        f.write(f"  - High Performing: {len(df[df['category']=='High'])}\n")
        f.write(f"  - Low Performing: {len(df[df['category']=='Low'])}\n\n")
        
        # Add performance scores
        f.write("PERFORMANCE SCORES:\n")
        f.write("-" * 80 + "\n")
        f.write("\nScore Calculation: Weighted average of 5 signals (0-100 scale)\n")
        f.write("  - Higher energy variance, motion, speaking rate, hook = Better\n")
        f.write("  - Lower silence ratio = Better\n\n")
        
        for _, row in df.sort_values('performance_score', ascending=False).iterrows():
            score = row.get('performance_score', np.nan)
            if pd.notna(score):
                f.write(f"{row['stream_id']:15} [{row['category']:4}]: {score:5.1f}/100\n")
            else:
                f.write(f"{row['stream_id']:15} [{row['category']:4}]: N/A (missing data)\n")
        f.write("\n")
        
        f.write("SIGNIFICANT FINDINGS:\n")
        f.write("-" * 80 + "\n")
        
        if not stats_df.empty:
            significant = stats_df[stats_df['p_value'] < 0.05].sort_values('cohens_d', ascending=False)
            
            for _, row in significant.iterrows():
                direction = "higher" if row['cohens_d'] > 0 else "lower"
                f.write(f"\n{row['feature'].replace('_', ' ').upper()}:\n")
                f.write(f"  High performers have {direction} values (d={row['cohens_d']:.2f}, p={row['p_value']:.4f})\n")
                f.write(f"  High: {row['high_mean']:.4f} vs Low: {row['low_mean']:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"  ✓ Saved: {output_path}")

def main():
    """Main analysis pipeline."""
    print("\n" + "=" * 80)
    print("STREAM PERFORMANCE ANALYSIS PIPELINE")
    print("=" * 80)
    
    # Load data
    df = load_features()
    
    # Handle missing data
    df_clean = handle_missing_data(df)
    
    if len(df_clean) < 2:
        print("\n❌ ERROR: Insufficient data for analysis (need at least 2 complete streams)")
        sys.exit(1)
    
    # Statistical comparison
    stats_df = compare_groups(df_clean)
    
    # Visualizations
    create_visualizations(df_clean, stats_df)
    
    # Summary report
    generate_summary_report(df_clean, stats_df)
    
    print("\n" + "=" * 80)
    print("Analysis Complete")
    print("=" * 80)
    
    # Display scores
    if 'performance_score' in df_clean.columns:
        print("\nPerformance Scores:")
        print("-" * 60)
        for _, row in df_clean.sort_values('performance_score', ascending=False).iterrows():
            score = row.get('performance_score', np.nan)
            if pd.notna(score):
                print(f"  {row['stream_id']:20} [{row['category']:4}]: {score:5.1f}/100")
        print()
    
    print("\nGenerated files:")
    print("  - results/features.csv")
    print("  - results/comparison_boxplots.png")
    print("  - results/effect_sizes.png")
    print("  - results/analysis_summary.txt")
    print()

if __name__ == "__main__":
    main()
