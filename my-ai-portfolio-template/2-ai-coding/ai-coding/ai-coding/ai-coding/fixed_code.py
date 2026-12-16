
# Student Marks Calculator
# Corrected code using numeric conversion

marks = ["80", "75", "90"]

# Convert string values into integers
numeric_marks = [int(mark) for mark in marks]

total = sum(numeric_marks)
average = total / len(numeric_marks)

print("Total Marks:", total)
print("Average Marks:", average)
