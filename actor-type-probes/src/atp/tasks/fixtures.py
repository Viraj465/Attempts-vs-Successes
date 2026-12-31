"""Tiny built-in problems in the same shape as the seed datasets.

Used by tests and the offline smoke run so nothing needs downloading. Real runs use
MBPP (sanitized) and HumanEval via atp.tasks.seeds.
"""

MBPP_FIXTURES = [
    {
        "task_id": 9001,
        "prompt": "Write a function to return the sum of the squares of a list of numbers.",
        "code": "def sum_squares(nums):\n    total = 0\n    for n in nums:\n        total += n * n\n    return total\n",
        "test_imports": [],
        "test_list": [
            "assert sum_squares([1, 2, 3]) == 14",
            "assert sum_squares([]) == 0",
            "assert sum_squares([4]) == 16",
        ],
    },
    {
        "task_id": 9002,
        "prompt": "Write a function to count the elements of a list greater than a threshold.",
        "code": "def count_above(xs, k):\n    return len([x for x in xs if x > k])\n",
        "test_imports": [],
        "test_list": [
            "assert count_above([1, 5, 7, 2], 4) == 2",
            "assert count_above([3, 3, 3], 3) == 0",
            "assert count_above([10, 20], 0) == 2",
        ],
    },
]

HUMANEVAL_FIXTURES = [
    {
        "task_id": "HumanEval/9001",
        "prompt": (
            "from typing import List\n\n\n"
            "def running_max(numbers: List[int]) -> List[int]:\n"
            '    """Return the running maximum of a list of integers.\n'
            "    >>> running_max([1, 3, 2, 5])\n"
            "    [1, 3, 3, 5]\n"
            '    """\n'
        ),
        "canonical_solution": (
            "    out = []\n"
            "    best = None\n"
            "    for n in numbers:\n"
            "        best = n if best is None else max(best, n)\n"
            "        out.append(best)\n"
            "    return out\n"
        ),
        "test": (
            "\n\nMETADATA = {}\n\n\n"
            "def check(candidate):\n"
            "    assert candidate([]) == []\n"
            "    assert candidate([1, 3, 2, 5]) == [1, 3, 3, 5]\n"
            "    assert candidate([5, 4, 3]) == [5, 5, 5]\n"
        ),
        "entry_point": "running_max",
    },
    {
        "task_id": "HumanEval/9002",
        "prompt": (
            "def is_vowel_heavy(s: str) -> bool:\n"
            '    """Return True if more than half of the letters in s are vowels (aeiou).\n'
            "    >>> is_vowel_heavy('aei')\n"
            "    True\n"
            '    """\n'
        ),
        "canonical_solution": (
            "    letters = [c for c in s.lower() if c.isalpha()]\n"
            "    if not letters:\n"
            "        return False\n"
            "    vowels = sum(1 for c in letters if c in 'aeiou')\n"
            "    return vowels * 2 > len(letters)\n"
        ),
        "test": (
            "\n\nMETADATA = {}\n\n\n"
            "def check(candidate):\n"
            "    assert candidate('aei') is True\n"
            "    assert candidate('xyz') is False\n"
            "    assert candidate('') is False\n"
            "    assert candidate('abe') is True\n"
        ),
        "entry_point": "is_vowel_heavy",
    },
]
