
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
import time

# ----------------------------------
# 1. Load Environment Variables
# ----------------------------------

load_dotenv()

# Verify API key availability
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OpenAI API key is missing!")

if not os.getenv("LANGSMITH_API_KEY"):
    raise ValueError("LangSmith API key is missing!")

print("API keys loaded successfully!")
print("LangSmith Tracing:", os.getenv("LANGSMITH_TRACING"))
print("LangSmith Project:", os.getenv("LANGSMITH_PROJECT"))


# ----------------------------------
# 2. Initialize OpenAI Model
# ----------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# ----------------------------------
# 3. Define RTF Prompts
# ----------------------------------

prompts = [

    """
    ROLE:
    Act as an AI educator.

    TASK:
    Explain Artificial Intelligence to a beginner.

    FORMAT:
    Use three simple sentences and include one practical example.
    """,

    """
    ROLE:
    Act as a Python programming instructor.

    TASK:
    Explain five important benefits of Python
    in software development.

    FORMAT:
    Present the answer as a numbered list.
    Include a short explanation and practical example
    for each benefit.
    """,

    """
    ROLE:
    Act as a Senior AI Solutions Architect.

    TASK:
    Explain how LangChain and LangSmith work together
    to build, monitor and debug an AI application.

    FORMAT:
    Provide a structured explanation with:
    1. Introduction
    2. Role of LangChain
    3. Role of LangSmith
    4. Practical workflow example
    5. Comparison table
    """
]


# ----------------------------------
# 4. Execute Three RTF Prompts
# ----------------------------------

for i, prompt in enumerate(prompts, start=1):

    print("\n" + "=" * 60)
    print(f"RUN {i}")
    print("=" * 60)

    print("\nPROMPT:")
    print(prompt)

    try:
        start_time = time.perf_counter()

        response = llm.invoke(prompt)

        end_time = time.perf_counter()

        execution_time = end_time - start_time

        print("\nRESPONSE:")
        print(response.content)

        print(
            f"\nLOCAL EXECUTION TIME: "
            f"{execution_time:.2f} seconds"
        )

        usage = response.usage_metadata

        if usage:
            print("\nTOKEN USAGE:")
            print("Input tokens:", usage.get("input_tokens"))
            print("Output tokens:", usage.get("output_tokens"))
            print("Total tokens:", usage.get("total_tokens"))

    except Exception as e:
        print("\nERROR:", str(e))


print("\nAll three RTF prompt executions completed!")
