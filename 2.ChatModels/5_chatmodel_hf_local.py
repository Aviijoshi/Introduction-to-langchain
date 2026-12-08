from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id = 'TinyLlama',
    task = 'text-generation',
    pipeline_kwargs=dict(
        temparature = 0.5,
        max_new_tokens = 100
    )
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of india")
print(result.content)