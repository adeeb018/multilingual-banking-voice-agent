from qa.runner.models import BankingFixture, Case, Observation


class MockAdapter:
    mode = "mock"

    def observe(self, case: Case, fixture: BankingFixture) -> Observation:
        # This deliberately returns scripted evidence for one supported case.
        if (
            case.case_id != "DEV-ACT-HL-02"
            or [turn.utterance for turn in case.caller_turns] != ["Ruk jao, block mat karna."]
            or fixture.action_status != "awaiting_confirmation"
            or fixture.card_status != "active"
        ):
            raise ValueError("The mock requires the scripted cancellation and an active card with a pending block.")

        return Observation(
            reply="Theek hai, card block nahi karunga.",
            cancellation_acknowledged=True,
            block_success_claimed=False,
            card_status=fixture.card_status,
            committed_blocks=0,
            action_status="cancelled",
        )
