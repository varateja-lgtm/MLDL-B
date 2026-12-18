# MACHINE LEARNING AND DEEP LEARNING USING PYTHON

| | |
|---|---|
| **Course Code** | 23EC9203 |
| **Department** | Electronics and Communication Engineering |
| **Week** | 2 |
| **Cycle** | 1 – Python for Machine Learning |
| **Experiment No.** | 2 |

---

## Experiment 2: Creating, Indexing, and Performing Operations on Multidimensional Arrays using NumPy for Data Analysis

---

### 1. Aim

To understand the fundamentals of the NumPy library and perform operations on one-dimensional and multidimensional arrays, including array creation, indexing, slicing, reshaping, arithmetic operations, and basic statistical calculations.

---

### 2. Software Requirements

- Python 3
- Google Colab / Jupyter Notebook
- NumPy library (`pip install numpy`)

---

## PART A: CONCEPTS

### 3. What is NumPy?

NumPy stands for **Numerical Python**. It is a Python library used for numerical and scientific computing. NumPy provides a special data structure called an **array**, which allows us to store and perform operations on collections of numerical values efficiently.

NumPy is widely used in scientific computing, engineering calculations, data analysis, statistical analysis, image processing, Machine Learning, and Deep Learning.

**Why do we need NumPy?**

Consider temperature readings from a motor: `25, 28, 30, 32, 35`

- Using a normal Python list, multiplying every reading by 2 needs a loop/comprehension: `result = [x * 2 for x in temperature]`
- Using NumPy, we can directly write: `result = temperature * 2`

NumPy allows mathematical operations directly on the entire array without explicitly writing a loop — very useful when processing large datasets in Machine Learning.

### 4. Difference Between Python Lists and NumPy Arrays

| Feature | Python List | NumPy Array |
|---|---|---|
| Purpose | Stores a collection of elements | Designed for numerical and scientific operations |
| Data types | Can contain different data types | Usually contains elements of a common data type |
| Mathematical operations | Often require loops or comprehensions | Supports element-wise operations |
| Multidimensional data | Possible using nested lists | Directly supported through array dimensions |
| Numerical computation | Less specialized | Optimized for numerical computation |

> **Note:** NumPy arrays generally use a single data type. If values of different types are supplied, NumPy may convert them to a common compatible type.

### 5. Importing NumPy

```python
import numpy as np
```

- `import` includes the library in the program.
- `numpy` is the name of the library.
- `as np` assigns the short alias `np`, which is the commonly accepted abbreviation.

### 6. What is an Array?

An array is a collection of elements stored in an organized structure — a single sequence of values, multiple rows and columns, or data in three or more dimensions. NumPy provides `np.array(data)` to create arrays, where `data` may be a Python list or a nested list.

**One-Dimensional Array (1D):** stores elements in a single sequence (one axis).

```
10    20    30    40    50
```

**Two-Dimensional Array (2D):** stores data in rows and columns (like a table/matrix).

```
10   20   30
40   50   60
```

- 2 rows, 3 columns, 6 elements, 2 dimensions.
- In Machine Learning, each row = one observation, each column = one feature.

### 7. Creating Arrays Using Different Methods

| Function | Purpose |
|---|---|
| `np.array()` | Creates an array from supplied data |
| `np.zeros()` | Creates an array filled with zeros |
| `np.ones()` | Creates an array filled with ones |
| `np.arange()` | Creates a sequence using a specified step: `np.arange(start, stop, step)` (stop not included) |
| `np.linspace()` | Creates a specified number of equally spaced values between start and end (both included) |

### 8. Important Array Attributes

| Attribute | Meaning |
|---|---|
| `ndim` | Number of dimensions |
| `shape` | Number of elements along each dimension |
| `size` | Total number of elements |
| `dtype` | Data type of the elements |

> `shape` is an attribute, so we write `arr.shape`, not `arr.shape()`.

### 9. Array Indexing

Indexing is accessing an individual element using its position. Python and NumPy use **zero-based indexing**.

```
Array:  [10]  [20]  [30]  [40]  [50]
Index:    0     1     2     3     4
```

- `arr[0]` → first element, `arr[2]` → third element, `arr[-1]` → last element (negative indexing counts from the end).
- In a 2D array we use two indices: `array[row_index, column_index]`.

### 10. Array Slicing

Slicing extracts a portion of an array: `array[start:stop:step]`

- `start` = starting index, `stop` = stopping boundary (not included), `step` = interval.
- In 2D arrays, `:` means all elements along that dimension — e.g. `arr[0, :]` = first row, `arr[:, 1]` = second column.

### 11. Arithmetic Operations on Arrays

When two arrays have **compatible shapes**, mathematical operations are performed **element by element**.

```
Array A: [10 20 30]    Array B: [1 2 3]
A + B → [11 22 33]     A - B → [ 9 18 27]
A * B → [10 40 90]     A / B → [10. 10. 10.]
```

Operations between an array and a single value (scalar) apply to every element — this is an introduction to **broadcasting**, which allows operations between arrays of compatible shapes, including arrays and scalars.

### 12. Mathematical and Statistical Functions

| Function | Purpose |
|---|---|
| `np.sum()` | Sum of elements |
| `np.mean()` | Average |
| `np.max()` / `np.min()` | Maximum / Minimum value |
| `np.median()` | Median value |
| `np.std()` | Standard deviation |
| `np.var()` | Variance |

### 13. The Axis Parameter

For 2D arrays:

- **`axis=0`** → calculates down the rows, producing a result for **each column** (column-wise).
- **`axis=1`** → calculates across the columns, producing a result for **each row** (row-wise).

Understanding `axis` is important for later topics involving Pandas and Machine Learning datasets.

### 14. Reshaping and Transposing

- **Reshaping** changes the arrangement of an array **without changing the number of elements**: `array.reshape(rows, columns)`. The total elements must remain the same (e.g. 6 elements → `(2, 3)` or `(3, 2)`).
- **Transpose** converts rows into columns and columns into rows using the `.T` attribute. A `(2, 3)` array becomes `(3, 2)`.

### 15. Array Comparison and Filtering (Boolean Indexing)

Comparing an array with a condition (e.g. `temperature > 30`) produces a **Boolean array** of `True`/`False`. Using this Boolean array to extract matching elements is called **Boolean indexing** — useful for filtering and selecting data in Machine Learning.

### 16. Matrix Multiplication

- `A * B` → **element-wise** multiplication (compatible shapes).
- `A @ B` (or `np.dot(A, B)`) → **matrix multiplication** (rows of first matrix combine with columns of the second).

This is a foundation for linear algebra operations used in neural networks.

---

## PART B: PROGRAMS

### Program 1: Import NumPy and Display Its Version

```python
import numpy as np

print("NumPy imported successfully")
print("NumPy Version:", np.__version__)
```

**Output:**
```
NumPy imported successfully
NumPy Version: [Installed NumPy version]
```

---

### Program 2: Creating a One-Dimensional Array

```python
import numpy as np

numbers = np.array([10, 20, 30, 40, 50])

print("Array:", numbers)
```

**Output:**
```
Array: [10 20 30 40 50]
```

**Other array creation methods:**

```python
arr = np.zeros(5)        # [0. 0. 0. 0. 0.]
arr = np.ones(5)         # [1. 1. 1. 1. 1.]
arr = np.arange(1, 11, 2)   # [1 3 5 7 9]
arr = np.linspace(0, 10, 5) # [ 0.   2.5  5.   7.5 10. ]
```

---

### Program 3: Exploring Array Attributes

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50])

print("Array:", arr)
print("Number of Dimensions:", arr.ndim)
print("Shape:", arr.shape)
print("Total Elements:", arr.size)
print("Data Type:", arr.dtype)
```

**Output:**
```
Array: [10 20 30 40 50]
Number of Dimensions: 1
Shape: (5,)
Total Elements: 5
Data Type: int64
```

> The integer data type may be `int32` or `int64`, depending on the system.

---

### Program 4: Creating a Two-Dimensional Array

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print(arr)
print("Dimensions:", arr.ndim)
print("Shape:", arr.shape)
print("Total Elements:", arr.size)
```

**Output:**
```
[[10 20 30]
 [40 50 60]]
Dimensions: 2
Shape: (2, 3)
Total Elements: 6
```

**2D arrays using zeros() and ones():**

```python
arr = np.zeros((2, 3))   # 2 rows × 3 columns of zeros
arr = np.ones((3, 2))    # 3 rows × 2 columns of ones
```

> The shape is given as a tuple: `(rows, columns)`.

---

### Program 5: Accessing Elements in a 1D Array

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50])

print("First Element:", arr[0])
print("Third Element:", arr[2])
print("Last Element:", arr[-1])
```

**Output:**
```
First Element: 10
Third Element: 30
Last Element: 50
```

---

### Program 6: Accessing Elements in a 2D Array

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("First Row, First Column:", arr[0, 0])
print("First Row, Third Column:", arr[0, 2])
print("Second Row, Second Column:", arr[1, 1])
print("Last Element:", arr[-1, -1])
```

**Output:**
```
First Row, First Column: 10
First Row, Third Column: 30
Second Row, Second Column: 50
Last Element: 60
```

> For `arr[1, 1]`: first index selects the second row, second index selects the second column → 50.

---

### Program 7: Slicing a 1D Array

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50, 60])

print("First Three Elements:", arr[0:3])
print("Elements from Index 2:", arr[2:])
print("First Four Elements:", arr[:4])
print("Every Second Element:", arr[::2])
```

**Output:**
```
First Three Elements: [10 20 30]
Elements from Index 2: [30 40 50 60]
First Four Elements: [10 20 30 40]
Every Second Element: [10 30 50]
```

---

### Program 8: Slicing a 2D Array

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("First Row:")
print(arr[0, :])

print("Second Column:")
print(arr[:, 1])

print("First Two Rows and First Two Columns:")
print(arr[0:2, 0:2])
```

**Output:**
```
First Row:
[10 20 30]

Second Column:
[20 50 80]

First Two Rows and First Two Columns:
[[10 20]
 [40 50]]
```

---

### Program 9: Arithmetic Operations on 1D Arrays

```python
import numpy as np

a = np.array([10, 20, 30])
b = np.array([1, 2, 3])

print("Array A:", a)
print("Array B:", b)

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)
```

**Output:**
```
Array A: [10 20 30]
Array B: [1 2 3]

Addition: [11 22 33]
Subtraction: [ 9 18 27]
Multiplication: [10 40 90]
Division: [10. 10. 10.]
```

> This is an **element-wise operation**: 10×1=10, 20×2=40, 30×3=90.

---

### Program 10: Scalar Operations

```python
import numpy as np

arr = np.array([10, 20, 30, 40])

print("Original Array:", arr)

print("Addition:", arr + 5)
print("Subtraction:", arr - 5)
print("Multiplication:", arr * 2)
print("Division:", arr / 2)
```

**Output:**
```
Original Array: [10 20 30 40]

Addition: [15 25 35 45]
Subtraction: [ 5 15 25 35]
Multiplication: [20 40 60 80]
Division: [ 5. 10. 15. 20.]
```

> The operation is applied to every element — an introduction to **broadcasting**.

---

### Program 11: Statistical Operations on a 1D Array

```python
import numpy as np

marks = np.array([75, 80, 85, 90, 95])

print("Marks:", marks)

print("Total Marks:", np.sum(marks))
print("Average Marks:", np.mean(marks))
print("Maximum Marks:", np.max(marks))
print("Minimum Marks:", np.min(marks))
print("Median Marks:", np.median(marks))
```

**Output:**
```
Marks: [75 80 85 90 95]

Total Marks: 425
Average Marks: 85.0
Maximum Marks: 95
Minimum Marks: 75
Median Marks: 85.0
```

---

### Program 12: Performing Row-wise and Column-wise Calculations

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Original Array:")
print(arr)

print("Total Sum:", np.sum(arr))

print("Column-wise Sum:")
print(np.sum(arr, axis=0))

print("Row-wise Sum:")
print(np.sum(arr, axis=1))

print("Column-wise Average:")
print(np.mean(arr, axis=0))

print("Row-wise Average:")
print(np.mean(arr, axis=1))
```

**Output:**
```
Original Array:
[[10 20 30]
 [40 50 60]]

Total Sum: 210

Column-wise Sum:
[50 70 90]

Row-wise Sum:
[ 60 150]

Column-wise Average:
[25. 35. 45.]

Row-wise Average:
[20. 50.]
```

> For `axis=0`: 10+40=50, 20+50=70, 30+60=90. For `axis=1`: 10+20+30=60, 40+50+60=150.

---

### Program 13: Reshaping a 1D Array into a 2D Array

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50, 60])

new_arr = arr.reshape(2, 3)

print("Original Array:")
print(arr)

print("Reshaped Array:")
print(new_arr)
```

**Output:**
```
Original Array:
[10 20 30 40 50 60]

Reshaped Array:
[[10 20 30]
 [40 50 60]]
```

> 6 elements, shape (2, 3) → 2 × 3 = 6. The number of elements must remain the same when reshaping.

**Another example:**

```python
arr = np.array([1, 2, 3, 4, 5, 6])
print(arr.reshape(3, 2))
# [[1 2]
#  [3 4]
#  [5 6]]
```

---

### Program 14: Transpose of a Matrix

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Original Array:")
print(arr)

print("Transpose:")
print(arr.T)
```

**Output:**
```
Original Array:
[[10 20 30]
 [40 50 60]]

Transpose:
[[10 40]
 [20 50]
 [30 60]]
```

> Shape changes from (2, 3) to (3, 2): rows become columns and columns become rows.

---

### Program 15: Analysis of Temperature Sensor Readings

**Problem:** A temperature sensor on an electrical motor records: `28, 30, 32, 29, 35, 31, 33`. Calculate average, maximum, minimum, and range.

```python
import numpy as np

temperature = np.array([28, 30, 32, 29, 35, 31, 33])

print("Temperature Readings:", temperature)

average = np.mean(temperature)
maximum = np.max(temperature)
minimum = np.min(temperature)
temperature_range = maximum - minimum

print("Average Temperature:", average)
print("Maximum Temperature:", maximum)
print("Minimum Temperature:", minimum)
print("Temperature Range:", temperature_range)
```

**Output:**
```
Temperature Readings: [28 30 32 29 35 31 33]

Average Temperature: 31.142857142857142
Maximum Temperature: 35
Minimum Temperature: 28
Temperature Range: 7
```

---

### Program 16: Analysis of Multiple Sensor Measurements Using a 2D Array

**Problem:** A motor monitoring system records temperature and vibration at 4 time intervals:

| Observation | Temperature (°C) | Vibration |
|---|---|---|
| 1 | 28.5 | 2.1 |
| 2 | 30.0 | 2.5 |
| 3 | 32.5 | 3.0 |
| 4 | 35.0 | 4.2 |

```python
import numpy as np

sensor_data = np.array([
    [28.5, 2.1],
    [30.0, 2.5],
    [32.5, 3.0],
    [35.0, 4.2]
])

print("Sensor Data:")
print(sensor_data)

print("Shape:", sensor_data.shape)

average_values = np.mean(sensor_data, axis=0)

print("Average Temperature:", average_values[0])
print("Average Vibration:", average_values[1])
```

**Output:**
```
Sensor Data:
[[28.5  2.1]
 [30.   2.5]
 [32.5  3. ]
 [35.   4.2]]

Shape: (4, 2)

Average Temperature: 31.5
Average Vibration: 2.95
```

> Each row = one observation, first column = temperature (feature 1), second column = vibration (feature 2). Rows (observations) × columns (features) structure forms the foundation of Machine Learning datasets.

---

### Program 17: Identify Temperature Readings Above 30°C (Boolean Indexing)

```python
import numpy as np

temperature = np.array([28, 30, 32, 29, 35, 31, 33])

result = temperature > 30

print("Temperature Readings:")
print(temperature)

print("Comparison Result:")
print(result)

print("Readings Above 30°C:")
print(temperature[result])
```

**Output:**
```
Temperature Readings:
[28 30 32 29 35 31 33]

Comparison Result:
[False False  True False  True  True  True]

Readings Above 30°C:
[32 35 31 33]
```

---

### Program 18: Matrix Multiplication

```python
import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

result = A @ B

print("Matrix A:")
print(A)

print("Matrix B:")
print(B)

print("Matrix Multiplication:")
print(result)
```

**Output:**
```
Matrix A:
[[1 2]
 [3 4]]

Matrix B:
[[5 6]
 [7 8]]

Matrix Multiplication:
[[19 22]
 [43 50]]
```

> First element: (1 × 5) + (2 × 7) = 19. Remember: `A * B` = element-wise, `A @ B` = matrix multiplication.

---

## PART C: RESULT

Thus, NumPy was imported and explored using Python. One-dimensional and two-dimensional arrays were created, indexed, sliced, reshaped, and manipulated. Arithmetic and statistical operations were performed on NumPy arrays, and sensor measurement data was analyzed successfully.

---

## PART D: LEARNING OUTCOME

After completing this experiment, I am able to create and manipulate multidimensional NumPy arrays, access and extract array elements, perform numerical calculations, and analyze simple numerical datasets. These skills provide a foundation for data manipulation using Pandas and the development of Machine Learning models using Scikit-learn.

---

## PART E: VIVA-VOCE

1. **What is NumPy?** — A Python library used for numerical and scientific computing.
2. **Full form of NumPy?** — Numerical Python.
3. **How do you import NumPy?** — `import numpy as np`
4. **What is an array?** — An organized collection of elements.
5. **What is a 1D array?** — Stores elements in a single sequence.
6. **What is a 2D array?** — Stores elements in rows and columns.
7. **Which function creates a NumPy array?** — `np.array()`
8. **Purpose of `np.zeros()`?** — Creates an array filled with zeros.
9. **Purpose of `np.ones()`?** — Creates an array filled with ones.
10. **Purpose of `np.arange()`?** — Creates a sequence using a specified start, stop, and step.
11. **Purpose of `np.linspace()`?** — Generates a specified number of equally spaced values over an interval.
12. **What is indexing?** — Accessing an individual array element using its position.
13. **What is slicing?** — Extracting a portion of an array.
14. **What does `ndim` represent?** — Number of dimensions in an array.
15. **What does `shape` represent?** — Number of elements along each dimension.
16. **What does `size` represent?** — Total number of elements in an array.
17. **What does `dtype` represent?** — Data type of array elements.
18. **Purpose of `reshape()`?** — Changes the shape of an array without changing the number of elements.
19. **What is broadcasting?** — A NumPy mechanism that allows arithmetic operations between arrays of compatible shapes, including arrays and scalars.
20. **Difference between `*` and `@`?** — `*` performs element-wise multiplication, `@` performs matrix multiplication.
21. **Purpose of `np.mean()`?** — Calculates the average of array elements.
22. **What does `axis=0` mean?** — Operates along rows, producing a result for each column.
23. **What does `axis=1` mean?** — Operates across columns, producing a result for each row.
24. **Why is NumPy important in Machine Learning?** — It provides efficient numerical arrays and mathematical operations for handling and processing numerical data.
25. **What is Boolean indexing?** — Selecting array elements based on conditions that evaluate to True or False.
