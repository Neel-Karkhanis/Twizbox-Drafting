# Fahrenheit to Celsius Converter
# A simple Python script to convert temperatures from Fahrenheit to Celsius


def fahrenheit_to_celsius(fahrenheit):
    """
    Convert temperature from Fahrenheit to Celsius.
    
    Formula: C = (F - 32) * 5/9
    
    Args:
        fahrenheit (float): Temperature in Fahrenheit.
    
    Returns:
        float: Temperature in Celsius.
    """
    celsius = (fahrenheit - 32) * 5 / 9
    return celsius


def main():
    print("Fahrenheit to Celsius Converter")
    print("------------------------------")
    
    try:
        # Get input from the user
        fahrenheit_input = input("Enter temperature in Fahrenheit: ")
        fahrenheit = float(fahrenheit_input)
        
        # Convert to Celsius
        celsius = fahrenheit_to_celsius(fahrenheit)
        
        # Display the result
        print(f"\n{fahrenheit}°F is equal to {celsius:.2f}°C")
    except ValueError:
        print("\nError: Please enter a valid number for temperature.")


if __name__ == "__main__":
    main()