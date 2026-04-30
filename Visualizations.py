"""
Electric Vehicle Population Data — Visualization Program
=======================================================
Dataset : EV Population Dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# 1. GLOBAL STYLE

sns.set_theme(style='white')
BLUE  = sns.color_palette("Blues", 10)
GREEN = sns.color_palette("Greens", 10)


def apply_style():
    ax = plt.gca()
    ax.set_facecolor('white')
    for spine in ax.spines.values():
        spine.set_visible(True)



# 2. LOAD & CLEAN DATA

def load_and_clean(file_path):

    print("\nLoading data...")
    df = pd.read_csv(file_path, low_memory=False)

    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().dropna(how='all')

    df['Model Year'] = pd.to_numeric(df['Model Year'], errors='coerce')
    df['Electric Range'] = pd.to_numeric(df['Electric Range'], errors='coerce')

    df = df[df['Model Year'] >= 1900]

    df['Electric Range'] = df['Electric Range'].fillna(df['Electric Range'].median())
    df['Model Year'] = df['Model Year'].astype(int)

    df['EV_Type'] = df['Electric Vehicle Type'].apply(
        lambda x: 'BEV' if 'Battery' in str(x) else 'PHEV'
    )

    return df


# 3. VISUALIZATION

def plot_all(df):

    yr = df['Model Year'].value_counts().sort_index()

    # ---------------- CHART 1 ----------------
    yr = df['Model Year'].value_counts().sort_index()

    plt.figure(figsize=(12,6))
    sns.barplot(x=yr.index, y=yr.values, palette='viridis')
    plt.title("EV Count by Year")
    plt.xlabel("Year")
    plt.ylabel("No.of EV")
    apply_style()
    plt.show()


    # ---------------- CHART 2 ----------------
    plt.figure(figsize=(12,6))
    sns.lineplot(x=yr.index, y=yr.values, marker='o', color=BLUE[7], linewidth=2.5)
    plt.title("EV Growth Trend")
    apply_style()
    plt.xlabel("Year")
    plt.ylabel("Growth")
    plt.show()


    # ---------------- CHART 3 ----------------
    ev_type = df['EV_Type'].value_counts()

    plt.figure(figsize=(7,7))
    plt.pie(ev_type.values,labels=ev_type.index, autopct='%1.1f%%',colors=[GREEN[4], GREEN[7]])
    plt.title("EV Type Distribution")
    plt.show()


    # ---------------- CHART 4----------------
    plt.figure(figsize=(10,6))
    sns.histplot(df['Electric Range'],bins=40, kde=True, color=GREEN[6], edgecolor='black',alpha=0.8)
    plt.title("Electric Range Distribution")
    plt.xlabel("Range in KWH")
    plt.ylabel("No of Electric Vehicles")
    apply_style()
    plt.show()


    # ---------------- CHART 5 ----------------
    plt.figure(figsize=(10,6))
    sns.kdeplot(df['Electric Range'], fill=True, color=GREEN[8], alpha=0.6)
    plt.title("Range Density")
    plt.xlabel("Electric Range in miles")
    plt.ylabel("probability density")
    apply_style()
    plt.show()


    # ---------------- CHART 6 ----------------
    plt.figure(figsize=(8,6))
    sns.boxplot(data=df, x='EV_Type',   palette=[GREEN[4], GREEN[7]])
    plt.title("Range by EV Type")
    apply_style()
    plt.show()


    # ---------------- CHART 7----------------
    plt.figure(figsize=(10,6))
    sns.countplot(data=df, x='EV_Type', palette=[GREEN[4], GREEN[7]])
    plt.title("Vehicle Count by Type")
    apply_style()
    plt.show()


    # ---------------- CHART 8 ----------------
    top_makes = df['Make'].value_counts().head(10)

    plt.figure(figsize=(10,6))
    sns.barplot(x=top_makes.values, y=top_makes.index, palette=GREEN)
    plt.title("Top 10 EV Makes")
    plt.xlabel("Number of Vehicles")
    plt.ylabel("Model")
    plt.show()


    # ---------------- CHART 9 ----------------
    top8 = df['Make'].value_counts().head(8).index
    recent_years = sorted(df['Model Year'].unique())[-8:]

    heat_df = (df[df['Make'].isin(top8) & df['Model Year'].isin(recent_years)]
               .groupby(['Make', 'Model Year']).size().unstack(fill_value=0))

    plt.figure(figsize=(12,6))
    sns.heatmap(
        heat_df, annot=True,fmt='d', cmap='YlGnBu', linewidths=0.2, linecolor='white',cbar_kws={'label': 'Vehicle Count'})
    plt.title("Heatmap: Top Makes vs Recent Years")
    plt.xlabel("Model Year")
    plt.ylabel("Maker")
    plt.show()


    # ---------------- CHART 10 ----------------
    plt.figure(figsize=(10,6))
    sns.scatterplot(data=df, x='Model Year', y='Electric Range',color=BLUE[7], alpha=0.5)
    plt.title("Range vs Year")
    plt.xlabel("Number of Vehicles")
    plt.ylabel("Range(Miles)")
               
    apply_style()
    plt.show()


    print("\n" + "="*70)
    print("DONE")
    print("="*70)


# MAIN

def main():

    file_path = '/Users/shashank/Downloads/Electric_Vehicle_Population_Data.csv'

    df = load_and_clean(file_path)

    plot_all(df)


# RUN

if __name__ == "__main__":
    main()
