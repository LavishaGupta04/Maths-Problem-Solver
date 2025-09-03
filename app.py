import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMChain,LLMMathChain
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import AgentType
from langchain.agents import Tool,initialize_agent
from langchain.callbacks import StreamlitCallbackHandler
from langchain.prompts import PromptTemplate

#Streamlit app
st.title("Text to Math Problem Solver with Gemma2")

api_key=st.sidebar.text_input("Enter your GROQ api key",type='password')
if not api_key:
    st.info("Please add your GROQ api key to continue")
    st.stop()
model=ChatGroq(model='gemma2-9b-it',groq_api_key=api_key,streaming=True)

#Initializing the wikipedia tool
wiki_wrapper=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name='wikipedia',
    func=wiki_wrapper.run,
    description='A Tool for searching the internet to find the various information on the topics mentioned.'
)

#Initialize the maths tool
math_chain=LLMMathChain(llm=model)
calculator=Tool(
    name='calculator',
    func=math_chain.run,
    description='A tool to solve the mathematics problem.' \
    ' Only mathematics problem need to be inputted.'
)


#Creating a prompt
prompt=''' 
You are an agent that can solve all the mathematics problem.
Logically arrive at the solution and provide the explanation
and display it in point wise manner for the following question.
Qusetion:{question}
Answer:
'''
prompt_template=PromptTemplate(
    input_variables=['question'],
    template=prompt
)

#Combine all of tehse using chain
chain=LLMChain(
    llm=model,
    prompt=prompt_template
)

#Creating a reasoning ttol
reasoning_tool=Tool(
    name='Reasoning Tool',
    func=chain.run,
    description='A tool for logic based and reasoning questions.'
)


#Initializing an agent
agent=initialize_agent(
    tools=[wikipedia_tool,
           reasoning_tool,
           calculator],
    llm=model,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)


#Chat messages

if 'messages' not in st.session_state:
    st.session_state.messages=[
        {'role':'assistant',
         'content':'Hi! I am a maths chatbot that can answer all your maths queries.'}
    ]
for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])

user_question=st.text_input("Enter your maths query")

if st.button("Find my answer"):
    if user_question:
        with st.spinner("Generating Response"):
            st.session_state.messages.append({'role':'user','content':user_question})
            st.chat_message('user').write(user_question)
            
            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response=agent.run(user_question,callbacks=[st_cb])
            st.session_state.messages.append({'role':'assistant','content':response})
            st.success(response)
    else:
        st.warning("Please enter your maths query first.")