import os
import time
import json
import requests
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from groq import Groq

# ---- Configuration ----
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
WEATHER_API_KEY = os.environ["WEATHER_API_KEY"]
CITY = "Islamabad"
SENDER_EMAIL = os.environ["SENDER_EMAIL"]
SENDER_PASSWORD = os.environ["SENDER_PASSWORD"]
RECEIVER_EMAIL = os.environ["RECEIVER_EMAIL"]

client = Groq(api_key=GROQ_API_KEY)


# ---- Tool 1: Weather ----
def get_weather(city):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city},PK&appid={WEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=10)
        data = response.json()

        if data.get("cod") != 200:
            return json.dumps({"error": f"City not found or API error: {data.get('message', 'unknown')}"})

        weather_summary = {
            "temperature_celsius": data["main"]["temp"],
            "humidity_percent": data["main"]["humidity"],
            "wind_speed_ms": data["wind"]["speed"],
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"]
        }
        return json.dumps(weather_summary)

    except Exception as e:
        return json.dumps({"error": f"Failed to fetch weather: {str(e)}"})


# ---- Tool 2: Email ----
def send_email(subject, body):
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        server.quit()
        return json.dumps({"status": "Email sent successfully!"})

    except smtplib.SMTPAuthenticationError:
        return json.dumps({"error": "Gmail login failed. Check your App Password."})
    except Exception as e:
        return json.dumps({"error": f"Failed to send email: {str(e)}"})


# ---- Tool Definitions ----
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather data for a given city including temperature, humidity, wind speed, and condition.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The name of the city to get weather for"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email with a given subject and body text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "The subject line of the email"},
                    "body": {"type": "string", "description": "The full body text of the email"}
                },
                "required": ["subject", "body"]
            }
        }
    }
]

available_functions = {
    "get_weather": get_weather,
    "send_email": send_email
}


# ---- Validation Helpers ----
def numbers_match(weather_data, email_body):
    temp_variants = [str(weather_data["temperature_celsius"]), str(round(weather_data["temperature_celsius"]))]
    humidity = str(weather_data["humidity_percent"])
    temp_found = any(t in email_body for t in temp_variants)
    humidity_found = humidity in email_body
    return temp_found and humidity_found


def has_lazy_language(body_text):
    lazy_phrases = [
        "check yourself", "check the conditions yourself", "figure out",
        "on your own", "as you see fit", "based on your judgment"
    ]
    body_lower = body_text.lower()
    return any(phrase in body_lower for phrase in lazy_phrases)


# ---- Agent ----
def run_agent():
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise weather-reporting assistant. You must ALWAYS use tools to get "
                "real data — never guess, estimate, or use prior knowledge about typical weather. "
                "When writing an email, you must copy the EXACT numbers returned by the get_weather "
                "tool, character for character. Never use placeholders or brackets."
            )
        },
        {
            "role": "user",
            "content": (
                f"Step 1: Call the get_weather tool for city '{CITY}'.\n"
                f"Step 2: Using the exact numbers from the tool result, write a SHORT and SIMPLE email "
                f"for a general reader (not a weather expert). Structure it like this:\n"
                f"- One line with temperature, humidity, wind speed, and condition.\n"
                f"- Exactly 3 short precaution bullet points, each ONE simple sentence, in easy "
                f"beginner-friendly English (no technical jargon, no long explanations).\n"
                f"Keep the whole email under 100 words. Do NOT tell the reader to figure out "
                f"precautions on their own — write the 3 precautions yourself, briefly.\n"
                f"Step 3: Call send_email once with this short, complete content."
            )
        }
    ]

    max_steps = 5
    max_retries = 3
    last_weather_data = None

    for step in range(max_steps):
        response = None
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0
                )
                break
            except Exception as e:
                print(f"Attempt {attempt+1} failed: {e}")
                time.sleep(3)

        if response is None:
            print("Agent stopped: API failed after multiple attempts.")
            return

        response_message = response.choices[0].message
        messages.append(response_message)
        tool_calls = response_message.tool_calls

        if tool_calls:
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                print(f"AI decided to use tool: {function_name} with input: {function_args}")

                if function_name == "send_email":
                    body_text = function_args.get("body", "")

                    if "{" in body_text or "[insert" in body_text.lower() or "[temperature" in body_text.lower():
                        print("REJECTED: placeholder detected.")
                        messages.append({
                            "role": "tool", "tool_call_id": tool_call.id, "name": function_name,
                            "content": json.dumps({"error": "Email contained placeholders. Use exact numeric values."})
                        })
                        continue

                    if last_weather_data and not numbers_match(last_weather_data, body_text):
                        print("REJECTED: numbers don't match actual weather data.")
                        messages.append({
                            "role": "tool", "tool_call_id": tool_call.id, "name": function_name,
                            "content": json.dumps({"error": "Numbers don't match real data.", "correct_data": last_weather_data})
                        })
                        continue

                    if has_lazy_language(body_text):
                        print("REJECTED: lazy language detected.")
                        messages.append({
                            "role": "tool", "tool_call_id": tool_call.id, "name": function_name,
                            "content": json.dumps({"error": "Write the 3 precautions yourself, briefly."})
                        })
                        continue

                function_to_call = available_functions[function_name]
                function_response = function_to_call(**function_args)
                print(f"Tool result: {function_response}")

                if function_name == "get_weather":
                    parsed = json.loads(function_response)
                    if "error" not in parsed:
                        last_weather_data = parsed

                messages.append({
                    "role": "tool", "tool_call_id": tool_call.id,
                    "name": function_name, "content": function_response
                })

                if function_name == "send_email":
                    result = json.loads(function_response)
                    if "status" in result:
                        print("Email sent successfully — agent stopping.")
                    else:
                        print("Email failed — agent stopping.")
                    return
        else:
            print("Agent finished without sending email.")
            print(response_message.content)
            return

    print("Agent stopped after reaching max steps.")


# ---- Run ----
if __name__ == "__main__":
    run_agent()
