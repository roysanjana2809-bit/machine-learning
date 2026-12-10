{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "authorship_tag": "ABX9TyMO2uyKcZnkF0RBu3jM+zaw",
      "include_colab_link": true
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "view-in-github",
        "colab_type": "text"
      },
      "source": [
        "<a href=\"https://colab.research.google.com/github/roysanjana2809-bit/machine-learning/blob/main/a6.1.py\" target=\"_parent\"><img src=\"https://colab.research.google.com/assets/colab-badge.svg\" alt=\"Open In Colab\"/></a>"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "tV4dUiRRyanj",
        "outputId": "64b7942f-38b4-4e8d-daa5-1c7b7805ce56"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Depth\tTraining Accuracy\tTesting Accuracy\n",
            "2 \t 0.9667 \t\t 0.9333\n",
            "3 \t 0.9833 \t\t 0.9667\n",
            "5 \t 1.0 \t\t 0.9333\n",
            "None \t 1.0 \t\t 0.9333\n"
          ]
        }
      ],
      "source": [
        "\n",
        "from sklearn.datasets import load_iris\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "from sklearn.metrics import accuracy_score\n",
        "\n",
        "# Load dataset\n",
        "data = load_iris()\n",
        "X = data.data\n",
        "y = data.target\n",
        "\n",
        "# Split dataset\n",
        "X_train, X_test, y_train, y_test = train_test_split(\n",
        "    X, y, test_size=0.2, random_state=42, stratify=y\n",
        ")\n",
        "\n",
        "# Different tree depths\n",
        "depths = [2, 3, 5, None]\n",
        "\n",
        "print(\"Depth\\tTraining Accuracy\\tTesting Accuracy\")\n",
        "\n",
        "for depth in depths:\n",
        "    model = DecisionTreeClassifier(\n",
        "        criterion=\"gini\",\n",
        "        max_depth=depth,\n",
        "        random_state=42\n",
        "    )\n",
        "\n",
        "    model.fit(X_train, y_train)\n",
        "\n",
        "    train_pred = model.predict(X_train)\n",
        "    test_pred = model.predict(X_test)\n",
        "\n",
        "    train_acc = accuracy_score(y_train, train_pred)\n",
        "    test_acc = accuracy_score(y_test, test_pred)\n",
        "\n",
        "    print(depth, \"\\t\", round(train_acc, 4),\n",
        "          \"\\t\\t\", round(test_acc, 4))\n"
      ]
    },
    {
      "cell_type": "code",
      "source": [],
      "metadata": {
        "id": "3f-vIEbUytlY"
      },
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [],
      "metadata": {
        "id": "w-2bL9oPyuLP"
      },
      "execution_count": null,
      "outputs": []
    }
  ]
}