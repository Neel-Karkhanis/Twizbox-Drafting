def calculate_modulus(number, divisor):
    """
    Calculate the modulus of a given number.
    
    Parameters:
    number (int or float): The number to find the modulus of.
    divisor (int or float): The number to divide by.
    
    Returns:
    int or float: The modulus of the given number.
    """
    return number % divisor

# Example usage
if __name__ == "__main__":
    try:
        num = float(input("Enter the number: "))
        div = float(input("Enter the divisor: "))
        
        result = calculate_modulus(num, div)
        print(f"The modulus of {num} divided by {div} is {result}")
    except ValueError:
        print("Please enter valid numbers.")
    except ZeroDivisionError:
        print("Cannot divide by zero.")