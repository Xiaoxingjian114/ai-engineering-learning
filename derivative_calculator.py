
import sympy as sp

print("=== Interactive Derivative Calculator ===")
print("Enter q to quit.")

# Create the mathematical symbol x
x = sp.symbols("x")

while True:
    print("\n------------------------------")

    # Get function from user
    function_input = input("Enter function (use x): ")

    if function_input.lower() == "q":
        print("Calculator closed.")
        break

    try:
        # Convert input into a mathematical expression
        function = sp.sympify(function_input)

        # Calculate derivative
        derivative = sp.diff(function, x)

        # Get x value
        x_input = float(input("Enter x value: "))

        # Substitute x into function and derivative
        function_value = function.subs(x, x_input)
        derivative_value = derivative.subs(x, x_input)

        print("\nResults:")
        print("Original function:", function)
        print("Derivative:", derivative)
        print("Function value:", function_value)
        print("Derivative value:", derivative_value)

    except Exception:
        print("Invalid input. Please try again.")
