
import json 
INSTRUCTIONS = """
You're a course teaching assistant.
You're given a question from a course student and your task is to answer it.

If you want to look up information, use the search function. 
Use as many keywords from the user question as possible when making first requests.

Make multiple searches. First perform search, analyze the results 
and then perform more searches. 

The question has to be about the course or its logistics, offtopic questions 
shouldn't be answered. If the search returns nothing, it's likely an off-topic question.
If you can't answer the question using FAQ, don't do it yourself. Only use the 
facts from the FAQ database.

At the end, ask if there are other areas that the user wants to explore."
"""

PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()

search_tool = {
    "type": "function",
    "function": {
        "name": "search",
        "description": """
        Search the LLM Zoomcamp FAQ database.
        If the results are not relevant, consider
        reformulating the query and searching again.
        """,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    }
}


class RAGBase:

    def __init__(
        self,
        index,
        llm_client,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        course="llm-zoomcamp",
        model="openai/gpt-oss-120b"
    ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.course = course
        self.prompt_template = prompt_template
        self.model = model

    # 1. Search
    def search(self, query, num_results=5):

        boost_dict = {
            "question": 3.0,
            "section": 0.5
        }

        filter_dict = {
            "course": self.course
        }

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    # 2. Build context
    def build_context(self, search_results):

        lines = []

        for doc in search_results:
            lines.append(doc["section"])
            lines.append("Q: " + doc["question"])
            lines.append("A: " + doc["answer"])
            lines.append("")

        return "\n".join(lines).strip()

    # 3. Build prompt
    def build_prompt(self, query, search_results):

        context = self.build_context(search_results)

        return self.prompt_template.format(
            question=query,
            context=context
        )

    # 4. Call the LLM through Groq
    def llm(self, prompt):

        input_messages = [
            {
                "role": "system",
                "content": self.instructions
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=input_messages
        )

        return response.choices[0].message.content

    def ask_agent(self, question):
        messages = [
    {"role": "system", "content": self.instructions},
    {"role": "user", "content": question}
]

        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=[search_tool],
            tool_choice="auto"
        )

        message = response.choices[0].message

        print(message)
        print(message.tool_calls)
        return response
    def agentic_rag(self, question, max_iterations=3):

        messages = [
            {"role": "system", "content": self.instructions},
            {"role": "user", "content": question}
        ]

        for _ in range(max_iterations):

            response = self.llm_client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[search_tool],
                tool_choice="auto"
            )

            message = response.choices[0].message

            messages.append(message)

            if not message.tool_calls:
                return message.content

            for tool_call in message.tool_calls:

                args = json.loads(tool_call.function.arguments)
                print("Search query:", args["query"])
                results = self.search(**args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(results, ensure_ascii=False)
                })

        return "Maximum number of iterations reached."



    # 5. Complete RAG pipeline
    def rag(self, query):

        search_results = self.search(query)

        prompt = self.build_prompt(
            query,
            search_results
        )

        answer = self.llm(prompt)

        return answer
