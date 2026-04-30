"""
Electric Vehicle Population Data — Analysis Program
==================================================
Dataset : Washington State EV Registrations (DOL)
"""

import numpy as np
import pandas as pd



# DISPLAY SETTINGS (IMPORTANT)


pd.set_option('display.max_columns', None)     # show all columns
pd.set_option('display.width', 1000)           # wide display
pd.set_option('display.max_colwidth', None)    # full text in cells
pd.set_option('display.float_format', '{:.0f}'.format)  # remove scientific notation


# 1.LOAD DATA

def load_data(file_path):

    print("\nLoading data...")

    df = pd.read_csv(file_path, encoding='utf-8-sig', low_memory=False)

    # CLEAN COLUMN NAMES
    df.columns = df.columns.str.strip()

    # REMOVE DUPLICATES & EMPTY ROWS
    df = df.drop_duplicates()
    df = df.dropna(how='all')

    return df



# FUNCTION : DATA OVERVIEW


def show_basic_info(df):

    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)

    print("\nShape :", df.shape)
    print("Rows  :", df.shape[0])
    print("Cols  :", df.shape[1])

    print("\nINFO:")
    print(df.info())

    print("\nFIRST 5 ROWS:")
    print(df.head())

    print("\nLAST 5 ROWS:")
    print(df.tail())


# 2.CLEAN NUMERIC DATA


def clean_numeric(df):

    # CONVERT TO NUMERIC
    df['Electric Range'] = pd.to_numeric(df['Electric Range'], errors='coerce')
    df['Model Year']     = pd.to_numeric(df['Model Year'], errors='coerce')

    # FIX CENSUS TRACT (IMPORTANT)
    if '2020 Census Tract' in df.columns:
        df['2020 Census Tract'] = pd.to_numeric(df['2020 Census Tract'], errors='coerce')
        df['2020 Census Tract'] = df['2020 Census Tract'].fillna(0).astype('int64')

    # REMOVE INVALID YEARS
    df = df[df['Model Year'] >= 1900]

    # HANDLING MISSING VALUES
    df['Electric Range'] = df['Electric Range'].fillna(df['Electric Range'].median())

    # CONVERT YEAR TO INTEGER
    df['Model Year'] = df['Model Year'].astype(int)

    return df


# 3. STATISTICS


def show_statistics(df):

    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY")
    print("=" * 70)

    print("\nMissing Values:")
    print(df[['Electric Range', 'Model Year']].isnull().sum())

    print("\nBasic Statistics:")
    print(df[['Electric Range']].describe().round(2))

    print("\nElectric Range Summary:")

    print("Average :", round(df['Electric Range'].mean(), 2))
    print("Median  :", round(df['Electric Range'].median(), 2))
    print("Max     :", round(df['Electric Range'].max(), 2))
    print("Min     :", round(df['Electric Range'].min(), 2))


# 4. OUTLIER REMOVAL

def remove_outliers(df):

    print("\n" + "=" * 70)
    print("OUTLIER REMOVAL")
    print("=" * 70)

    Q1 = df['Electric Range'].quantile(0.25)
    Q3 = df['Electric Range'].quantile(0.75)
    IQR = Q3 - Q1

    before = df.shape[0]

    df = df[(df['Electric Range'] >= Q1 - 1.5 * IQR) &
            (df['Electric Range'] <= Q3 + 1.5 * IQR)]

    df = df.reset_index(drop=True)

    print("Rows Before :", before)
    print("Rows After  :", df.shape[0])

    return df


#5.NULL HANDLING

def handle_nulls(df):

    print("\n" + "=" * 100)
    print("NULL HANDLING")
    print("=" * 70)

    print("\nRemaining Nulls:")
    print(df.isnull().sum())

    df['County'] = df['County'].fillna('Unknown')
    df['City']   = df['City'].fillna('Unknown')

    return df


# 6. BASIC ANALYSIS

def basic_analysis(df):

    print("\n" + "=" * 70)
    print("BASIC ANALYSIS")
    print("=" * 100)

    # ENSURE COUNTS ARE INTEGER
    year_counts = df['Model Year'].value_counts().sort_index().astype(int)

    print("\nEV COUNT BY MODEL YEAR:")
    print(year_counts.to_string())

    print("\nVEHICLE TYPE BREAKDOWN:")
    print(df['Electric Vehicle Type'].value_counts())

    print("\nTOP 10 MAKES:")
    print(df['Make'].value_counts().head(10))

    print("\nTOP 10 MODELS:")
    print(df['Model'].value_counts().head(10))

    print("\nTOP 10 COUNTIES:")
    print(df['County'].value_counts().head(10))

    print("\nTOP 10 CITIES:")
    print(df['City'].value_counts().head(10))



#6. MAIN FUNCTION


def main():

    file_path = '/Users/shashank/Downloads/Electric_Vehicle_Population_Data.csv'

    df = load_data(file_path)

    show_basic_info(df)

    df = clean_numeric(df)

    show_statistics(df)

    df = remove_outliers(df)

    df = handle_nulls(df)

    basic_analysis(df)


#7. RUN PROGRAM
    

if __name__ == "__main__":
    main()
