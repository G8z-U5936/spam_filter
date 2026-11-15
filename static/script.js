 document.addEventListener("DOMContentLoaded", function () {

        // Get the required HTML elements
        const modelCards = document.querySelectorAll(".model-card");
        const selectedModelInput = document.getElementById("selectedModel");
        const messageInput = document.getElementById("messageInput");
        const characterCount = document.getElementById("characterCount");
        const clearButton = document.getElementById("clearButton");

        // Select a model when its card is clicked
        modelCards.forEach(function (card) {

            card.addEventListener("click", function () {

                // Remove the selected class from all cards
                modelCards.forEach(function (item) {
                    item.classList.remove("selected");
                });

                // Highlight the clicked card
                card.classList.add("selected");

                // Store the selected model name
                const modelName = card.dataset.model;
                selectedModelInput.value = modelName;

            });

        });

        // Update the character counter
        function updateCharacterCount() {

            const currentLength = messageInput.value.length;
            characterCount.textContent = currentLength + " / 10000";

        }

        // Update the counter whenever the user types
        messageInput.addEventListener("input", updateCharacterCount);

        // Clear the message when the Clear button is clicked
        clearButton.addEventListener("click", function () {

            messageInput.value = "";

            updateCharacterCount();

            messageInput.focus();

        });

        // Initialize the character counter
        updateCharacterCount();

        // Highlight the model selected by Flask
        const currentModel = selectedModelInput.value;

        modelCards.forEach(function (card) {

            if (card.dataset.model === currentModel) {
                card.classList.add("selected");
            }

        });

    });




    