"""LectureLens, lesson 1. Run with python lesson_01.py."""

# Search request: "Show me a loop example."
# We've counted the two words by hand for now.
# A (00:12) "A loop repeats instructions. A loop can run forever."
# B (02:10) "For example, a loop can print 7 three times."

# A weight is the number of points one occurrence earns.
loop_weight = 1
example_weight = 3

# Multiply each word count by its weight, then add the two contributions.
score_a = 2 * loop_weight + 0 * example_weight
score_b = 1 * loop_weight + 1 * example_weight

print("A at 00:12")
print("  Points from loop:", 2 * loop_weight)
print("  Points from example:", 0 * example_weight)
print("  Total:", score_a)

print("B at 02:10")
print("  Points from loop:", 1 * loop_weight)
print("  Points from example:", 1 * example_weight)
print("  Total:", score_b)

# Your turn. Keep the original weights and predict the ranking before running.
# C (04:30) "An apple is one example of a fruit. A pear is another example."
# Write your score_c line below, then uncomment the print line to check it.

# print("C at 04:30, total:", score_c)
