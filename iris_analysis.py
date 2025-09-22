
import pandas as pd
import matplotlib.pyplot as plt

# Task 1: Load and Explore the Dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

print("First 5 rows of the dataset:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

# Task 2: Basic Data Analysis
print("\nStatistical Summary:")
print(df.describe())

grouped = df.groupby('species').mean()
print("\nMean of features by species:")
print(grouped)

print("\nObservation:")
print("Setosa has the shortest sepal and petal lengths and widths. Virginica has the longest.")

# Task 3: Data Visualization

# 1. Line chart
plt.figure()
plt.plot(df.index, df['sepal_length'], label='Sepal Length')
plt.plot(df.index, df['petal_length'], label='Petal Length')
plt.title('Line Chart of Sepal and Petal Lengths')
plt.xlabel('Index')
plt.ylabel('Length (cm)')
plt.legend()
plt.grid(True)
plt.show()

# 2. Bar chart
plt.figure()
grouped['petal_length'].plot(kind='bar', color='skyblue')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.grid(True)
plt.show()

# 3. Histogram
plt.figure()
plt.hist(df['sepal_width'], bins=10, color='orange', edgecolor='black')
plt.title('Histogram of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

# 4. Scatter plot
plt.figure()
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal_length'], subset['petal_length'], label=species, color=colors[species])
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.grid(True)
plt.show()
