import asyncio

def get_model_output(run_scorer, prompt, config):
    import asyncio

    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        df = loop.run_until_complete(
            run_scorer(
                config["method"],
                prompt,
                config["model"],
                config["temperature"],
                config["api_key"]
            )
        )

        if df is None or df.empty:
            raise Exception("Empty response")

        response = df['response'].iloc[0]

        score = None
        if 'avg' in df.columns:
            score = df['avg'].iloc[0]

        return response, score

    except Exception as e:
        print("⚠️ API failed, switching to fallback:", str(e))

        # 🔥 FALLBACK LOGIC
        fallback_response = "API unavailable. Using fallback response."

        return fallback_response, None