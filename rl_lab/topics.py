"""Invented mini-lectures. Each row has a topic, a definition and an example."""

from environment import Task


TRAIN = [
    ("variables", "Variables are names that refer to stored values.",
     "For example, score = 10 stores ten under the name score."),
    ("functions", "Functions are reusable blocks of code that can accept inputs.",
     "Calling double(6) gives 12 when the function multiplies its input by two."),
    ("strings", "Strings are sequences of text characters.",
     "For instance, the string 'blue' contains four letters."),
    ("lists", "Lists are ordered collections that can be changed.",
     "An example list of scores is [7, 9, 3]."),
    ("exceptions", "Exceptions are signals that interrupt the normal flow of a program.",
     "Dividing 8 by 0 in Python raises a ZeroDivisionError."),
    ("recursion", "Recursion means a function calls itself on a smaller problem.",
     "For example, factorial(4) calls factorial(3) and multiplies the result by 4."),
    ("sorting", "Sorting puts items into a specified order.",
     "Sorting [3, 1, 2] in ascending order gives [1, 2, 3]."),
    ("queues", "A queue is a collection that removes the oldest item first.",
     "If Ava joins the queue before Ben, Ava is served first."),
    ("stacks", "Stacks store items in last-in, first-out order.",
     "Push 3 and then 8 onto a stack. The next pop returns 8."),
    ("caching", "Caching means keeping a result for faster access later.",
     "For instance, a browser saves a logo so the second visit loads it from disk."),
    ("unit tests", "Unit tests check one small piece of software in isolation.",
     "A test can check that add(2, 3) returns 5."),
    ("conditionals", "Conditionals choose which code runs based on a test.",
     "If the temperature exceeds 30 degrees, the program turns on a fan."),
    ("file paths", "File paths identify the locations of files in a directory structure.",
     "The path notes/week1.txt points to a text file inside the notes folder."),
    ("classes", "A class describes the data and behavior of its instances.",
     "For example, a Car class can give each car its own color and a start method."),
    ("boolean values", "A boolean value represents one of two truth states.",
     "The expression 9 > 4 evaluates to True."),
    ("type conversion", "Type conversion changes a value from one data type to another.",
     "For example, int('42') turns the text into the integer 42."),
]
VALIDATION = [
    ("arrays", "An array stores a sequence of elements at numbered positions.",
     "In the array [9, 3, 1], position zero holds 9."),
    ("nested lists", "Nested lists are lists that contain other lists.",
     "The list [[2, 3], [4, 5]] holds two rows of numbers."),
    ("parameters", "Parameters are names for the inputs in a function definition.",
     "In def greet(name), the parameter name can receive the value 'Mia'."),
    ("debugging", "Debugging is the process of finding and correcting software defects.",
     "I printed the counter, found it started at 1, and changed it to 0."),
]
TEST = [
    ("loops", "A loop repeats a block of instructions.",
     "For example, a loop can print 7 three times."),
    ("dictionaries", "Dictionaries associate unique keys with values.",
     "In the dictionary {'red': 3}, looking up 'red' gives 3."),
    ("sets", "A set is a collection of distinct elements.",
     "Converting [2, 2, 5] to a set leaves only 2 and 5."),
    ("slicing", "Slicing selects a range of elements from a sequence.",
     "For instance, slicing 'hello' from index 1 up to 4 gives 'ell'."),
    ("binary search", "Binary search repeatedly halves the search range in sorted data.",
     "To find 8 in [1, 4, 8], compare with 4 and then check the right half."),
    ("database indexes", "A database index is a structure that speeds up row lookups.",
     "A shop uses an index on email to find Ana's account in a million rows."),
    ("inheritance", "Inheritance lets a class reuse behavior from a parent class.",
     "For example, a Dog class inherits the sleep method from Animal."),
    ("comments", "Comments are notes in source code that the interpreter ignores.",
     "In Python, # convert to meters is a comment next to a calculation."),
]
AUDIT = [
    ("tuples", "A tuple is an ordered sequence whose entries cannot be reassigned.",
     "For example, the pair (3, 8) is a tuple of two coordinates."),
    ("string concatenation", "String concatenation joins pieces of text into one string.",
     "Adding 'rain' and 'bow' produces the string 'rainbow'."),
    ("default arguments", "Default arguments supply fallback values for omitted inputs.",
     "With def greet(name='Sam'), calling greet() uses the name Sam."),
    ("indentation", "Indentation is the whitespace at the beginning of a line of code.",
     "For instance, the print statement inside a Python if block starts four spaces in."),
    ("list comprehensions", "A list comprehension builds a list by applying an expression to items.",
     "The list comprehension [x*x for x in [2, 3]] returns [4, 9]."),
    ("integer division", "Integer division computes a whole-number quotient.",
     "In Python, 17 // 5 evaluates to 3."),
    ("feedback in a control system", "Feedback uses measured output to adjust what a system does next.",
     "A thermostat switches off the heater once the room reaches 20 degrees."),
    ("data validation", "Data validation checks whether an input satisfies required rules.",
     "For example, a form rejects the value 15 for a month number."),
]

# Both topics and question templates are disjoint across splits.
SPLITS = {
    "train": (TRAIN, [
        ("Give me a definition of {}.", "Give me an example of {}."),
        ("What does the term {} mean?", "Show {} in action."),
        ("Explain what {} means.", "Show a concrete use of {}."),
        ("How would you define {}?", "Can you illustrate {} with an example?"),
    ]),
    "validation": (VALIDATION, [
        ("What is meant by {}?", "Walk me through an example of {}."),
        ("Define {} for me.", "How might someone use {} in practice?"),
    ]),
    "test": (TEST, [
        ("Tell me the meaning of {}.", "Show me a practical example of {}."),
        ("What are we talking about when we say {}?", "What would {} look like in a program?"),
        ("I need a short definition of {}.", "Demonstrate {} for me."),
    ]),
    "audit": (AUDIT, [
        ("Give the meaning of {} in one sentence.", "Give a worked example of {}."),
        ("What is the basic idea behind {}?", "Can I see {} used in practice?"),
        ("How do you define {}?", "Illustrate {} with a concrete case."),
    ]),
}


def make_tasks(split):
    """Enumerate both equally likely search outcomes instead of relying on lucky draws."""
    rows, templates = SPLITS[split]
    tasks = []
    for index, (topic, definition, example) in enumerate(rows):
        clips = (definition, example)
        other = rows[(index + 1) % len(rows)]
        for pair in templates:
            for intent in (0, 1):  # 0 asks for a definition, 1 asks for an example.
                question = pair[intent].format(topic)
                for first in (0, 1):
                    grade = 5 if intent == first else 1
                    # Search either reveals the other clip on topic or a distractor.
                    tasks.append(Task(question, clips[first], clips[1-first], grade, 6-grade))
                    tasks.append(Task(question, clips[first], other[1+intent], grade, 0))
    return tasks
