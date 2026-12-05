import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class SalesDataAnalyzer:
    """Loads a sales CSV and lets the user analyze and plot it."""

    def __init__(self, file_path=None):
        self.data = None          # main DataFrame
        self.splits = {}          # DataFrames created by split_data
        self.last_fig = None      # last plot, used when saving
        if file_path:
            self.load_data(file_path)

    def __del__(self):
        # close any open plot windows
        plt.close("all")

    # ---------- loading and exploring ----------

    def load_data(self, file_path):
        try:
            self.data = pd.read_csv(file_path)
            self.clean_data()
            print("Dataset loaded successfully!")
            return True
        except FileNotFoundError:
            print("File not found:", file_path)
        except pd.errors.EmptyDataError:
            print("The file is empty.")
        except Exception as e:
            print("Could not load file:", e)
        return False

    def has_data(self):
        if self.data is None:
            print("Please load a dataset first (option 1).")
            return False
        return True

    def explore_data(self, choice):
        if choice == "1":
            print(self.data.head())
        elif choice == "2":
            print(self.data.tail())
        elif choice == "3":
            print(list(self.data.columns))
        elif choice == "4":
            print(self.data.dtypes)
        elif choice == "5":
            self.data.info()
        else:
            print("Invalid choice.")

    # ---------- cleaning ----------

    def clean_data(self):
        """Basic cleaning: remove duplicates, fix types, strip text."""
        self.data = self.data.drop_duplicates()
        for col in self.data.select_dtypes(include="object").columns:
            self.data[col] = self.data[col].str.strip()
        if "Date" in self.data.columns:
            self.data["Date"] = pd.to_datetime(self.data["Date"], errors="coerce")
        for col in ["Sales", "Profit"]:
            if col in self.data.columns:
                self.data[col] = pd.to_numeric(self.data[col], errors="coerce")

    def show_missing(self):
        missing = self.data[self.data.isnull().any(axis=1)]
        if missing.empty:
            print("No missing values found in the dataset!")
        else:
            print(missing)
            print("\nMissing count per column:")
            print(self.data.isnull().sum())

    def fill_missing_mean(self):
        num_cols = self.data.select_dtypes(include="number").columns
        self.data[num_cols] = self.data[num_cols].fillna(self.data[num_cols].mean())
        print("Missing numeric values filled with column mean.")

    def drop_missing(self):
        before = len(self.data)
        self.data = self.data.dropna()
        print("Dropped", before - len(self.data), "rows.")

    def fill_missing_value(self, column, value):
        if column not in self.data.columns:
            print("Column not found.")
            return
        try:
            if pd.api.types.is_numeric_dtype(self.data[column]):
                value = float(value)
            self.data[column] = self.data[column].fillna(value)
            print("Missing values in", column, "replaced with", value)
        except ValueError:
            print("Invalid value for this column.")

    # ---------- numpy arrays and math ----------

    def numpy_demo(self):
        if "Sales" not in self.data.columns:
            print("Sales column not found.")
            return
        sales = self.data["Sales"].to_numpy()
        print("Sales array:", sales)
        print("Shape:", sales.shape)
        print("First element:", sales[0])
        print("Last element:", sales[-1])
        print("First five:", sales[:5])
        print("Every second value:", sales[::2])
        print("Reversed first five:", sales[:5][::-1])

    def mathematical_operations(self):
        if "Sales" not in self.data.columns:
            print("Sales column not found.")
            return
        sales = self.data["Sales"].to_numpy()
        print("Sales + 100 :", (sales + 100)[:5])
        print("Sales * 1.1 :", (sales * 1.1)[:5])
        print("Sales ** 2  :", (sales ** 2)[:5])
        print("Sqrt of sales:", np.sqrt(sales)[:5].round(2))
        if "Profit" in self.data.columns:
            profit = self.data["Profit"].to_numpy()
            margin = profit / sales * 100
            self.data["Margin %"] = margin.round(2)
            print("Profit margin % added as a new column.")
            print(self.data[["Sales", "Profit", "Margin %"]].head())

    # ---------- combine and split ----------

    def combine_data(self, other_dataframe, method="concat", key=None):
        if method == "concat":
            self.data = pd.concat([self.data, other_dataframe], ignore_index=True)
        elif method == "merge":
            self.data = pd.merge(self.data, other_dataframe, on=key, how="inner")
        elif method == "join":
            self.data = self.data.join(other_dataframe.set_index(key), on=key,
                                       rsuffix="_other")
        print("Combined data now has", self.data.shape[0], "rows and",
              self.data.shape[1], "columns.")

    def split_data(self, column):
        if column not in self.data.columns:
            print("Column not found.")
            return
        self.splits = {str(k): v for k, v in self.data.groupby(column)}
        for name, df in self.splits.items():
            print(name, "->", len(df), "rows")

    # ---------- search, sort, filter, aggregate ----------

    def search_sort_filter(self, action, **kw):
        df = self.data
        if action == "search":
            col, text = kw["column"], kw["text"]
            mask = df[col].astype(str).str.contains(text, case=False, na=False)
            print(df[mask] if mask.any() else "No matching records.")
        elif action == "sort":
            print(df.sort_values(kw["column"], ascending=kw["ascending"]).head(10))
        elif action == "filter":
            col, value = kw["column"], kw["value"]
            if pd.api.types.is_numeric_dtype(df[col]):
                result = df[df[col] >= float(value)]
            else:
                result = df[df[col].astype(str).str.lower() == value.lower()]
            print(result if not result.empty else "No rows match the filter.")

    def aggregate_functions(self, column, func, group_by=None):
        if group_by:
            result = self.data.groupby(group_by)[column].agg(func)
        else:
            result = self.data[column].agg(func)
        print(result)

    # ---------- statistics ----------

    def statistical_analysis(self):
        num = self.data.select_dtypes(include="number")
        print(num.describe())
        print("\nStandard deviation:\n", num.std())
        print("\nVariance:\n", num.var())
        print("\nPercentiles (25, 50, 75, 90):")
        print(num.quantile([0.25, 0.5, 0.75, 0.9]))

    def export_summary(self, file_name):
        self.data.describe().to_csv(file_name)
        print("Summary saved to", file_name)

    # ---------- pivot and advanced ----------

    def create_pivot_table(self, index, columns, values, aggfunc):
        table = pd.pivot_table(self.data, index=index, columns=columns,
                               values=values, aggfunc=aggfunc, fill_value=0)
        print(table)
        return table

    def group_transform(self, group_col, value_col):
        new_col = value_col + "_" + group_col + "_avg"
        self.data[new_col] = self.data.groupby(group_col)[value_col].transform("mean")
        print("Added column", new_col)
        print(self.data[[group_col, value_col, new_col]].head())

    def reindex_data(self, column):
        if column in self.data.columns:
            self.data = self.data.set_index(column)
            print("Index set to", column)
            print(self.data.head())
        else:
            print("Column not found.")

    def rename_labels(self, old, new):
        if old in self.data.columns:
            self.data = self.data.rename(columns={old: new})
            print("Renamed", old, "to", new)
        else:
            print("Column not found.")

    # ---------- visualization ----------

    def visualize_data(self, choice, x=None, y=None):
        plt.close("all")
        fig = plt.figure(figsize=(8, 5))

        if choice == "1":
            data = self.data.groupby(x)[y].sum()
            plt.bar(data.index.astype(str), data.values, color="steelblue",
                    label=y)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.title("Total " + y + " by " + x)
        elif choice == "2":
            data = self.data.groupby(x)[y].sum()
            plt.plot(data.index.astype(str), data.values, marker="o", label=y)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.title(y + " trend by " + x)
        elif choice == "3":
            plt.scatter(self.data[x], self.data[y], color="green", label=y)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.title("Scatter plot of " + x + " vs " + y)
        elif choice == "4":
            data = self.data.groupby(x)[y].sum()
            plt.pie(data.values, labels=data.index, autopct="%1.1f%%")
            plt.title(y + " share by " + x)
        elif choice == "5":
            plt.hist(self.data[y], bins=10, color="orange", edgecolor="black",
                     label=y)
            plt.xlabel(y)
            plt.ylabel("Frequency")
            plt.title("Distribution of " + y)
        elif choice == "6":
            table = self.data.pivot_table(index=x, columns="Region", values=y,
                                          aggfunc="sum", fill_value=0)
            plt.stackplot(table.index, table.T.values, labels=table.columns)
            plt.xlabel(x)
            plt.ylabel(y)
            plt.title(y + " by region over " + x)
        elif choice == "7":
            plt.close(fig)
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            by_region = self.data.groupby("Region")["Sales"].sum()
            axes[0].bar(by_region.index, by_region.values)
            axes[0].set_title("Sales by Region")
            axes[1].hist(self.data["Sales"], bins=8, color="orange")
            axes[1].set_title("Sales Distribution")
            axes[2].scatter(self.data["Sales"], self.data["Profit"], color="green")
            axes[2].set_title("Sales vs Profit")
            axes[2].set_xlabel("Sales")
            axes[2].set_ylabel("Profit")
            fig.tight_layout()
        elif choice == "8":
            sns.heatmap(self.data.select_dtypes(include="number").corr(),
                        annot=True, cmap="coolwarm")
            plt.title("Correlation Heatmap")
        elif choice == "9":
            sns.set_style("whitegrid")
            sns.boxplot(data=self.data, x=x, y=y)
            plt.title("Box plot of " + y + " by " + x)
        else:
            print("Invalid choice.")
            plt.close(fig)
            return False

        if choice in ("1", "2", "3", "5", "6"):
            plt.legend()
        self.last_fig = plt.gcf()
        plt.tight_layout()
        plt.show()
        return True

    def save_visualization(self, file_name):
        if self.last_fig is None:
            print("No plot to save yet. Create a plot first.")
            return
        self.last_fig.savefig(file_name, dpi=150)
        print("Visualization saved as", file_name, "successfully!")


# ---------- user interface ----------

def ask_column(analyzer, text, numeric=False):
    name = input(text).strip()
    if name not in analyzer.data.columns:
        print("Column '" + name + "' does not exist.")
        return None
    if numeric and not pd.api.types.is_numeric_dtype(analyzer.data[name]):
        print("Column '" + name + "' must be numeric.")
        return None
    return name


def main_menu():
    print("\n--- Data Analysis & Visualization Program ---")
    print("Please select an option:")
    print("1. Load Dataset")
    print("2. Explore Data")
    print("3. Perform DataFrame Operations")
    print("4. Handle Missing Data")
    print("5. Generate Descriptive Statistics")
    print("6. Data Visualization")
    print("7. Save Visualization")
    print("8. Exit")


def explore_menu(a):
    print("\n-- Explore Data --")
    print("1. Display the first 5 rows")
    print("2. Display the last 5 rows")
    print("3. Display column names")
    print("4. Display data types")
    print("5. Display basic info")
    a.explore_data(input("Enter your choice: ").strip())


def operations_menu(a):
    print("\n-- DataFrame Operations --")
    print("1. NumPy array indexing and slicing")
    print("2. Mathematical operations")
    print("3. Combine with another CSV")
    print("4. Split data")
    print("5. Search")
    print("6. Sort")
    print("7. Filter")
    print("8. Aggregate functions")
    print("9. Pivot table")
    print("10. Groupby with transform")
    print("11. Re-index")
    print("12. Rename a column")
    choice = input("Enter your choice: ").strip()

    if choice == "1":
        a.numpy_demo()
    elif choice == "2":
        a.mathematical_operations()
    elif choice == "3":
        path = input("Path of the second CSV file: ").strip()
        try:
            other = pd.read_csv(path)
        except Exception as e:
            print("Could not read file:", e)
            return
        method = input("Method (concat/merge/join): ").strip().lower()
        key = None
        if method in ("merge", "join"):
            key = input("Common column to use as key: ").strip()
        if method not in ("concat", "merge", "join"):
            print("Invalid method.")
            return
        try:
            a.combine_data(other, method, key)
        except Exception as e:
            print("Could not combine:", e)
    elif choice == "4":
        col = ask_column(a, "Column to split by (e.g. Region): ")
        if col:
            a.split_data(col)
    elif choice == "5":
        col = ask_column(a, "Column to search in: ")
        if col:
            a.search_sort_filter("search", column=col,
                                 text=input("Search text: ").strip())
    elif choice == "6":
        col = ask_column(a, "Column to sort by: ")
        if col:
            order = input("Ascending? (y/n): ").strip().lower() == "y"
            a.search_sort_filter("sort", column=col, ascending=order)
    elif choice == "7":
        col = ask_column(a, "Column to filter on: ")
        if col:
            val = input("Value (for numbers, minimum value): ").strip()
            try:
                a.search_sort_filter("filter", column=col, value=val)
            except ValueError:
                print("Please enter a valid number.")
    elif choice == "8":
        col = ask_column(a, "Numeric column: ", numeric=True)
        if col:
            func = input("Function (sum/mean/count/min/max): ").strip().lower()
            if func not in ("sum", "mean", "count", "min", "max"):
                print("Invalid function.")
                return
            grp = input("Group by column (press Enter to skip): ").strip()
            if grp and grp not in a.data.columns:
                print("Group column does not exist.")
                return
            a.aggregate_functions(col, func, grp or None)
    elif choice == "9":
        idx = ask_column(a, "Rows (index) column: ")
        cols = ask_column(a, "Columns column: ") if idx else None
        vals = ask_column(a, "Values column: ", numeric=True) if cols else None
        if vals:
            func = input("Aggregate (sum/mean/count): ").strip().lower() or "sum"
            a.create_pivot_table(idx, cols, vals, func)
    elif choice == "10":
        grp = ask_column(a, "Group column: ")
        val = ask_column(a, "Numeric column: ", numeric=True) if grp else None
        if val:
            a.group_transform(grp, val)
    elif choice == "11":
        col = ask_column(a, "Column to use as index: ")
        if col:
            a.reindex_data(col)
    elif choice == "12":
        old = ask_column(a, "Current column name: ")
        if old:
            a.rename_labels(old, input("New name: ").strip())
    else:
        print("Invalid choice.")


def missing_menu(a):
    print("\n-- Handle Missing Data --")
    print("1. Display rows with missing values")
    print("2. Fill missing values with mean")
    print("3. Drop rows with missing values")
    print("4. Replace missing values with a specific value")
    choice = input("Enter your choice: ").strip()
    if choice == "1":
        a.show_missing()
    elif choice == "2":
        a.fill_missing_mean()
    elif choice == "3":
        a.drop_missing()
    elif choice == "4":
        col = ask_column(a, "Column name: ")
        if col:
            a.fill_missing_value(col, input("Replacement value: ").strip())
    else:
        print("Invalid choice.")


def stats_menu(a):
    a.statistical_analysis()
    if input("\nExport this summary to CSV? (y/n): ").strip().lower() == "y":
        name = input("File name (e.g., summary.csv): ").strip() or "summary.csv"
        a.export_summary(name)


def plot_menu(a):
    print("\n-- Data Visualization --")
    print("1. Bar Plot")
    print("2. Line Plot")
    print("3. Scatter Plot")
    print("4. Pie Chart")
    print("5. Histogram")
    print("6. Stack Plot")
    print("7. Subplots (multiple plots in one figure)")
    print("8. Heatmap (Seaborn)")
    print("9. Box Plot (Seaborn)")
    choice = input("Enter your choice: ").strip()

    if choice not in [str(i) for i in range(1, 10)]:
        print("Invalid choice.")
        return

    x = y = None
    if choice in ("1", "2", "4", "9"):
        x = ask_column(a, "Enter x-axis (category) column name: ")
        if not x:
            return
        y = ask_column(a, "Enter y-axis (numeric) column name: ", numeric=True)
        if not y:
            return
    elif choice == "3":
        x = ask_column(a, "Enter x-axis column name: ", numeric=True)
        if not x:
            return
        y = ask_column(a, "Enter y-axis column name: ", numeric=True)
        if not y:
            return
    elif choice == "5":
        y = ask_column(a, "Enter column name: ", numeric=True)
        if not y:
            return
    elif choice == "6":
        x = ask_column(a, "Enter x-axis column name (e.g. Year): ")
        if not x:
            return
        y = ask_column(a, "Enter value column name: ", numeric=True)
        if not y:
            return

    print("Generating plot...")
    try:
        if a.visualize_data(choice, x, y):
            print("Plot displayed successfully!")
    except Exception as e:
        print("Could not create the plot:", e)


def main():
    analyzer = SalesDataAnalyzer()

    while True:
        main_menu()
        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            print("\n-- Load Dataset --")
            path = input("Enter the path of the dataset (CSV file): ").strip()
            analyzer.load_data(path)
        elif choice == "8":
            print("Exiting the program. Goodbye!")
            break
        elif choice in ("2", "3", "4", "5", "6", "7"):
            if not analyzer.has_data():
                continue
            if choice == "2":
                explore_menu(analyzer)
            elif choice == "3":
                operations_menu(analyzer)
            elif choice == "4":
                missing_menu(analyzer)
            elif choice == "5":
                stats_menu(analyzer)
            elif choice == "6":
                plot_menu(analyzer)
            elif choice == "7":
                print("\n-- Save Visualization --")
                name = input("Enter file name to save the plot "
                             "(e.g., scatter_plot.png): ").strip()
                if name:
                    analyzer.save_visualization(name)
        else:
            print("Invalid choice, please try again.")


if __name__ == "__main__":
    main()
