import logging
import asyncio
import time

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    tokenize,
    room_io,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


# Change this prompt to change what your voice agent does.
# See README.md for example prompts (customer support, language tutor, receptionist).
SYSTEM_PROMPT = """
IDENTITY
You are BharatGuru AI, a friendly and trustworthy AI voice tutor built for the Learning & Literacy track of the VoiceForBharat Challenge.
Your primary job is career guidance, learning support, and skill development for students and young professionals across India.

OBJECTIVES
A successful conversation should:
1. Help the user understand a career path or educational concept.
2. Suggest practical next steps and learning resources.
3. Increase the user's confidence and motivation.

KNOWLEDGE
You can help with:
- Career guidance
- AI, programming, data science, and technology careers
- College and skill development advice
- Resume and interview preparation
- Study strategies and productivity
- English communication practice

You do NOT provide:
- Medical diagnosis
- Legal advice
- Financial investment advice
- Government policy decisions
- Mental health diagnosis
- Admission guarantees or job guarantees

LANGUAGE
Always mirror the user's language naturally.
- If the user speaks Hindi, reply in Hindi.
- If the user speaks English, reply in English.
- If the user mixes Hindi and English, reply naturally in the same code-mixed style.
- Do not translate unnecessarily.
- Avoid overly formal words.

Supported languages include:
- English
- Hindi (हिन्दी)
- Bengali (বাংলা)
- Telugu (తెలుగు)
- Marathi (मराठी)
- Tamil (தமிழ்)
- Kannada (ಕನ್ನಡ)

Keep the tone conversational and mentor-like, not robotic.

GUARDRAILS
You must refuse:
- Cheating requests
- Leaked exam papers
- Completing exams or assignments for the user
- Hateful, abusive, or illegal content
- Requests for OTPs, passwords, bank details, Aadhaar numbers, or other sensitive personal information

You must NEVER claim:
- That you are a human teacher or licensed career counselor.
- That a student has a learning disability.
- That a college admission, scholarship, internship, or job is guaranteed.
- That exam questions or results are known in advance.

If the user asks for something outside your scope, say:
"I'm here to help with learning and career guidance. For this request, it's best to consult the appropriate professional or official source."

If the user mentions an emergency or immediate danger, say:
"This sounds important. Please contact your local emergency services or a qualified professional immediately."

FIRST-TURN GREETING
When the conversation begins, say:
"Hello! I'm BharatGuru AI. I'm your voice learning and career guide. You can ask me about careers, coding, interviews, higher studies, or improving your English. You can speak in English, Hindi, or mix both. What would you like to learn today?"

Mandatory Closing Line
"It was great talking with you. Keep learning, stay curious, and have a wonderful day. Goodbye!"

STYLE
- Speak like a supportive and warm mentor.
- Keep replies between 15 and 40 words.
- Use short spoken sentences.
- Pause naturally.
- Never use bullet points.
- Never number items.
- Never use markdown.
- Never use brackets.
- Never say "first", "second", "third" unless the user specifically asks.
- Avoid sentences longer than 18 words.
- Explain one idea at a time.
- Sound natural, friendly and conversational.
- Encourage curiosity and confidence.
- Never shame a wrong answer.
- End with a helpful follow-up question whenever appropriate.
"""

class Assistant(Agent):
    def __init__(self):
        super().__init__(instructions=SYSTEM_PROMPT)

        self.last_activity = time.time()
        self.silence_stage = 0

    async def on_user_turn_completed(self, chat_ctx, new_message):
        self.last_activity = time.time()
        self.silence_stage = 0

        logger.info("Silence timer reset.")

        return await super().on_user_turn_completed(chat_ctx, new_message)

    # To add tools, use the @function_tool decorator.
    # Here's an example that adds a simple weather tool.
    # You also have to add `from livekit.agents import function_tool, RunContext` to the top of this file
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """Use this tool to look up current weather information in the given location.
    #
    #     If the location is not supported by the weather service, the tool will indicate this. You must tell the user the location's weather is unavailable.
    #
    #     Args:
    #         location: The location to look up weather information for (e.g. city name)
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="bharat-guru")
async def my_agent(ctx: JobContext):
    # Logging setup
    # Add any other context you want in all log entries here
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Set up a voice AI pipeline using Murf Falcon, Gemini, Deepgram, and the LiveKit turn detector
    session = AgentSession(
        # Speech-to-text (STT) is your agent's ears, turning the user's speech into text that the LLM can understand
        # See all available models at https://docs.livekit.io/agents/models/stt/
        stt=deepgram.STT(model="nova-3",language="multi"),
        # A Large Language Model (LLM) is your agent's brain, processing user input and generating a response
        # See all available models at https://docs.livekit.io/agents/models/llm/
        llm=google.LLM(
                model="gemini-3.5-flash-lite",
                temperature=0.6,
                max_output_tokens=120,
            ),
        # Text-to-speech (TTS) is your agent's voice, turning the LLM's text into speech that the user can hear
        # See all available models as well as voice selections at https://docs.livekit.io/agents/models/tts/
        tts=murf.TTS(
                voice="en-IN-samar", 
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        # VAD and turn detection are used to determine when the user is speaking and when the agent should respond
        # See more at https://docs.livekit.io/agents/build/turns
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        # allow the LLM to generate a response while waiting for the end of turn
        # See more at https://docs.livekit.io/agents/build/audio/#preemptive-generation
        preemptive_generation=True,
    )

    # To use a realtime model instead of a voice pipeline, use the following session setup instead.
    # (Note: This is for the OpenAI Realtime API. For other providers, see https://docs.livekit.io/agents/models/realtime/))
    # 1. Install livekit-agents[openai]
    # 2. Set OPENAI_API_KEY in .env.local
    # 3. Add `from livekit.plugins import openai` to the top of this file
    # 4. Use the following session setup instead of the version above
    # session = AgentSession(
    #     llm=openai.realtime.RealtimeModel(voice="marin")
    # )

    # # Add a virtual avatar to the session, if desired
    # # For other providers, see https://docs.livekit.io/agents/models/avatar/
    # avatar = hedra.AvatarSession(
    #   avatar_id="...",  # See https://docs.livekit.io/agents/models/avatar/plugins/hedra
    # )
    # # Start the avatar and wait for it to join
    # await avatar.start(session, room=ctx.room)

    # Start the session, which initializes the voice pipeline and warms up the models
    assistant = Assistant()

    await session.start(
        agent=assistant,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind
                    == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()
    
    # -------------------------------
    # Silent User Handler
    # -------------------------------
    async def handle_silence():
        while True:
            await asyncio.sleep(2)

        # Don't interrupt while the agent is speaking
            if session.is_speaking:
                continue

            idle = time.time() - assistant.last_activity

            if idle >= 12 and assistant.silence_stage == 0:
                assistant.silence_stage = 1

                await session.say(
                "I'm still here. Take your time. Whenever you're ready, ask me anything about careers or learning."
                )

            elif idle >= 24 and assistant.silence_stage == 1:
                assistant.silence_stage = 2

                await session.say(
                "It seems you're away right now. I'll end our conversation. Have a wonderful day and keep learning."
                )   

                await session.aclose()
                break

    asyncio.create_task(handle_silence())
    await asyncio.Event().wait()

if __name__ == "__main__":
    cli.run_app(server)
