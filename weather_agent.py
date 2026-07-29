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


# ---- Tool 2: Email (HTML format) ----
def send_email(subject, body_html):
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = subject
        msg.attach(MIMEText(body_html, "html"))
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


# ---- Agent ----
def run_agent():
    email_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather data for a given city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "The city name"}
                    },
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "provide_precautions",
                "description": "Provide exactly two short safety precautions based on the weather data.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "precaution_1": {"type": "string", "description": "First precaution, under 8 words, simple English"},
                        "precaution_2": {"type": "string", "description": "Second precaution, under 8 words, simple English"}
                    },
                    "required": ["precaution_1", "precaution_2"]
                }
            }
        }
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise weather assistant. Always use the get_weather tool to fetch real data — "
                "never guess. After getting the weather data, call provide_precautions with exactly two "
                "short, simple safety precautions relevant to that exact weather."
            )
        },
        {
            "role": "user",
            "content": f"Get the weather for '{CITY}' and then provide two short precautions for it."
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
                    tools=email_tools,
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

                if function_name == "get_weather":
                    function_response = get_weather(**function_args)
                    print(f"Tool result: {function_response}")

                    parsed = json.loads(function_response)
                    if "error" not in parsed:
                        last_weather_data = parsed

                    messages.append({
                        "role": "tool", "tool_call_id": tool_call.id,
                        "name": function_name, "content": function_response
                    })

                elif function_name == "provide_precautions":
                    if not last_weather_data:
                        print("REJECTED: precautions given before weather data.")
                        messages.append({
                            "role": "tool", "tool_call_id": tool_call.id, "name": function_name,
                            "content": json.dumps({"error": "Call get_weather first."})
                        })
                        continue

                    temp = last_weather_data["temperature_celsius"]
                    wind = last_weather_data["wind_speed_ms"]
                    p1 = function_args["precaution_1"]
                    p2 = function_args["precaution_2"]

                    subject = f"Weather Alert for {CITY}"
                    body = f"""
<html>
<body style="font-family: Arial, sans-serif; font-size: 14px; color: #333;">
    <p>Dear Sir,</p>
    <p>Today's weather in <b>{CITY}</b>: <b>{temp}°C</b>, wind speed <b>{wind} m/s</b>.</p>
    <p><b>Precautions:</b></p>
    <ul>
        <li>{p1}</li>
        <li>{p2}</li>
    </ul>
    <p>Regards,<br>
    Weather Alert System</p>
</body>
</html>
"""

                    result = send_email(subject, body)
                    print(f"Tool result: {result}")

                    messages.append({
                        "role": "tool", "tool_call_id": tool_call.id,
                        "name": function_name, "content": result
                    })

                    result_parsed = json.loads(result)
                    if "status" in result_parsed:
                        print("Email sent successfully — agent stopping.")
                    else:
                        print("Email failed — agent stopping.")
                    return
        else:
            print("Agent finished without completing task.")
            print(response_message.content)
            return

    print("Agent stopped after reaching max steps.")


# ---- Run ----
if __name__ == "__main__":
    run_agent()
