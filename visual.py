"""
Electric Vehicle Population Data — Advanced Visualization Dashboard
===================================================================
Dataset : EV Population Dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


plt.style.use("seaborn-v0_8-whitegrid")

sns.set_theme(
    style="whitegrid",
    context="talk",
    font_scale=0.9
)

BLUE = sns.color_palette("crest", 10)
GREEN = sns.color_palette("flare", 10)
GRADIENT = sns.color_palette("viridis", 20)

TITLE_COLOR = "#1B1F3B"

def apply_style(title, xlabel="", ylabel=""):

    ax = plt.gca()

    # Background
    ax.set_facecolor("#FAFAFA")

    # Border Styling
    for spine in ax.spines.values():
        spine.set_color("#DDDDDD")
        spine.set_linewidth(1.2)

    # Grid
    ax.grid(True, linestyle='--', alpha=0.3)

    # Titles
    plt.title(
        title,
        fontsize=20,
        fontweight='bold',
        color=TITLE_COLOR,
        pad=18
    )

    plt.xlabel(xlabel, fontsize=13, fontweight='bold')
    plt.ylabel(ylabel, fontsize=13, fontweight='bold')



# ------------------------------------------------------------
# 2. LOAD & CLEAN DATA
# ------------------------------------------------------------

def load_and_clean(file_path):

    print("\nLoading data...")

    df = pd.read_csv(file_path, low_memory=False)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Remove duplicates and empty rows
    df = df.drop_duplicates().dropna(how='all')

    # Convert columns
    df['Model Year'] = pd.to_numeric(df['Model Year'], errors='coerce')
    df['Electric Range'] = pd.to_numeric(df['Electric Range'], errors='coerce')

    # Remove invalid years
    df = df[df['Model Year'] >= 1900]

    # Fill missing values
    df['Electric Range'] = df['Electric Range'].fillna(
        df['Electric Range'].median()
    )

    df['Model Year'] = df['Model Year'].astype(int)

    # Create EV Type
    df['EV_Type'] = df['Electric Vehicle Type'].apply(
        lambda x: 'BEV' if 'Battery' in str(x) else 'PHEV'
    )

    print("Data Loaded Successfully!")

    return df


# ------------------------------------------------------------
# 3. VISUALIZATION
# ------------------------------------------------------------

def plot_all(df):

    yr = df['Model Year'].value_counts().sort_index()

    # ============================================================
    # CHART 1 
    # ============================================================

    plt.figure(figsize=(14,6))

    ax = sns.barplot(
        x=yr.index,
        y=yr.values,
        palette=GRADIENT
    )

    # Value Labels
    for i, v in enumerate(yr.values):
        ax.text(
            i,
            v + max(yr.values)*0.01,
            str(v),
            ha='center',
            fontsize=8
        )

    apply_style(
        "EV Count by Year",
        "Year",
        "Number of EVs"
    )

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 2 
    # ============================================================

    plt.figure(figsize=(14,6))

    sns.lineplot(
        x=yr.index,
        y=yr.values,
        marker='o',
        linewidth=3,
        color=BLUE[7]
    )

    plt.fill_between(
        yr.index,
        yr.values,
        color=BLUE[5],
        alpha=0.2
    )

    apply_style(
        "EV Growth Trend Over Years",
        "Year",
        "Growth"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 3
    # ============================================================

    ev_type = df['EV_Type'].value_counts()

    plt.figure(figsize=(4,6))

    wedges, texts, autotexts = plt.pie(
        ev_type.values,
        labels=ev_type.index,
        autopct='%1.1f%%',
        startangle=90,
        colors=[GREEN[4], GREEN[8]],
        wedgeprops={'edgecolor':'white', 'linewidth':2},
        textprops={'fontsize':13}
    )

    # Donut Effect
    centre_circle = plt.Circle((0,0),0.60,fc='white')
    fig = plt.gcf()
    fig.gca().add_artist(centre_circle)

    plt.title(
        "EV Type Distribution",
        fontsize=20,
        fontweight='bold',
        pad=20
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 4 
    # ============================================================

    plt.figure(figsize=(12,6))

    sns.histplot(
        df['Electric Range'],
        bins=40,
        kde=True,
        color=GREEN[7],
        edgecolor='black',
        alpha=0.8
    )

    apply_style(
        "Electric Range Distribution",
        "Range (Miles)",
        "Vehicle Count"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 5 
    # ============================================================

    plt.figure(figsize=(12,6))

    sns.kdeplot(
        df['Electric Range'],
        fill=True,
        color=BLUE[6],
        linewidth=3,
        alpha=0.5
    )

    apply_style(
        "Range Density Curve",
        "Electric Range",
        "Probability Density"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 6 
    # ============================================================

    plt.figure(figsize=(8,6))

    sns.boxplot(
        data=df,
        x='EV_Type',
        y='Electric Range',
        palette=[GREEN[4], GREEN[8]],
        width=0.5
    )

    apply_style(
        "Electric Range by EV Type",
        "EV Type",
        "Electric Range"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 7 
    # ============================================================

    plt.figure(figsize=(8,6))

    ax = sns.countplot(
        data=df,
        x='EV_Type',
        palette=[GREEN[4], GREEN[8]]
    )

    # Labels
    for p in ax.patches:
        ax.annotate(
            f'{int(p.get_height())}',
            (p.get_x() + p.get_width()/2., p.get_height()),
            ha='center',
            va='bottom',
            fontsize=12
        )

    apply_style(
        "Vehicle Count by Type",
        "EV Type",
        "Count"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 8 : TOP MAKES
    # ============================================================

    top_makes = df['Make'].value_counts().head(10)

    plt.figure(figsize=(12,7))

    sns.barplot(
        x=top_makes.values,
        y=top_makes.index,
        palette="viridis"
    )

    apply_style(
        "Top 10 EV Manufacturers",
        "Number of Vehicles",
        "Manufacturer"
    )

    plt.tight_layout()
    plt.show()



    # ============================================================
    # CHART 9 
    # ============================================================

    top8 = df['Make'].value_counts().head(8).index
    recent_years = sorted(df['Model Year'].unique())[-8:]

    heat_df = (
        df[df['Make'].isin(top8) &
           df['Model Year'].isin(recent_years)]
        .groupby(['Make', 'Model Year'])
        .size()
        .unstack(fill_value=0)
    )

    plt.figure(figsize=(14,7))

    sns.heatmap(
        heat_df,
        annot=True,
        fmt='d',
        cmap='YlGnBu',
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'Vehicle Count'}
    )

    plt.title(
        "Heatmap: Top EV Makes vs Recent Years",
        fontsize=20,
        fontweight='bold',
        pad=18
    )

    plt.xlabel("Model Year")
    plt.ylabel("Manufacturer")

    plt.tight_layout()
    plt.show()


'''
    corr_df = df.select_dtypes(include=np.number)

    # Compute correlation matrix
    corr_matrix = corr_df.corr()

    # Plot Heatmap
    plt.figure(figsize=(14, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        linewidths=0.5,
        linecolor='white',
        cbar_kws={'label': 'Correlation Value'}
    )

    plt.title(
        "Correlation Heatmap of EV Dataset",
        fontsize=20,
        fontweight='bold',
        pad=18
    )

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.show()
'''

    # ============================================================
    # CHART 10 
    # ============================================================

    plt.figure(figsize=(12,6))

    sns.scatterplot(
        data=df,
        x='Model Year',
        y='Electric Range',
        hue='EV_Type',
        palette=[BLUE[7], GREEN[7]],
        alpha=0.7,
        s=70
    )

    apply_style(
        "Electric Range vs Model Year",
        "Model Year",
        "Electric Range"
    )

    plt.legend(title="EV Type")

    plt.tight_layout()
    plt.show()



    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "="*70)
    print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")
    print("="*70)




def main():

    file_path = '/Users/shashank/Downloads/Electric_Vehicle_Population_Data.csv'

    df = load_and_clean(file_path)

    plot_all(df)




if __name__ == "__main__":
    main()
