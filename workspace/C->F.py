def celsius_to_fahrenheit(celsius):
    return (celsius * 9/5) + 32

# Example usage
celsius_temperature = float(input("Enter temperature in Celsius: "))
fahrenheit_temperature = celsius_to_fahrenheit(celsius_temperature)
print(f"{celsius_temperature}°C is equal to {fahrenheit_temperature}°F")